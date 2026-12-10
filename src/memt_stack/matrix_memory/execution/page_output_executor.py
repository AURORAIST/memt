"""Experimental serial execution of bound full-output-Page plans.

The caller owns the transaction and snapshots. Kernels receive only borrowed
views and may not mutate inputs, retain views, or launch on another stream.
The ordinary Transaction remains the only publication authority.
"""

from contextlib import ExitStack
from dataclasses import dataclass
from time import monotonic_ns

from ..core.transaction import Transaction
from .page_output_plan import PageOutputPlan


def _slices(region):
    return tuple(slice(a, b) for a, b in zip(region.starts, region.stops))


@dataclass(frozen=True)
class TileInputs:
    """Unique physical Page views and a mapping of logical read fragments."""
    pages: tuple
    tile: object

    def fragments_for(self, read_index):
        """Yield (read-relative Region, borrowed strided input view)."""
        for frag in self.tile.fragments:
            if frag.read_index == read_index:
                yield frag.read_local_region, self.pages[frag.page_index][_slices(frag.page_local_region)]


class _TileOwners:
    """Keep failed cleanup owners available to Transaction.rollback."""
    def __init__(self, manager):
        self.manager = manager
        self.callbacks = []
        self.planning_runtime = None
        self.planning_entries = 0

    def add_lease(self, lease):
        self.callbacks.append(lambda: lease.close(wait=True))

    def add_buffer(self, buffer):
        self.callbacks.append(buffer.close)

    def close(self):
        while self.callbacks:
            self.callbacks[-1]()
            self.callbacks.pop()
        self.manager.reap(wait=True)
        if self.planning_entries:
            self.planning_runtime._release_planning_entries(self.planning_entries)
            self.planning_entries = 0


def _validate(tx, plan):
    if type(tx) is not Transaction or not isinstance(plan, PageOutputPlan):
        raise TypeError("Expected an ordinary Transaction and PageOutputPlan")
    tx._ensure_open()
    if tx.runtime is not plan.runtime or tx.descriptor != plan.output:
        raise ValueError("Output plan does not match the destination transaction")
    for source in plan.sources:
        if source.handle.object_id == tx.object_id:
            if source.snapshot.manifest_id != tx.base_snapshot.manifest_id:
                raise ValueError("In-place output must read its transaction base")


def execute_page_tile(tx, plan, coordinate, kernel, *, stream=None,
                      _bound_tile=None, _planning_lease=None):
    """Stage one planned Page. Never commit. Caller serializes execution.

    kernel(inputs, output, workspace, tile, stream) writes every output
    element and returns None. workspace is a managed uint8 buffer or None.
    The stream must also be used for all external operand dependencies.
    """
    _validate(tx, plan)
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    runtime = tx.runtime
    manager = runtime.device_residency
    owners = _TileOwners(manager)
    try:
        tile = plan.tile(coordinate) if _bound_tile is None else _bound_tile
        if tile.coordinate != tuple(coordinate):
            raise ValueError("Bound Tile coordinate mismatch")
        if _planning_lease is not None:
            owners.planning_runtime = runtime
            owners.planning_entries = _planning_lease.take(runtime)
        if runtime.device_pool.device.startswith("cuda"):
            import torch
            device = torch.device(runtime.device_pool.device)
            stream = torch.cuda.current_stream(device) if stream is None else stream
            if torch.device(stream.device) != device:
                raise ValueError("Execution stream does not match DevicePool")
        leases = []
        for page in tile.input_pages:
            binding = plan.sources[page.source]
            lease = binding.handle.lease_device_page(
                page.coordinate, snapshot=binding.snapshot, owner="planned-page-input"
            )
            owners.add_lease(lease)
            if lease.page_version_id != page.page_version_id:
                raise RuntimeError("Input PageVersion differs from plan")
            leases.append(lease)
        with tx.device_candidate(tile.coordinate, stream=stream) as out:
            scratch = None
            scratch_lease = None
            if tile.workspace_bytes:
                buffer = manager.allocate_workspace_buffer(
                    tile.workspace_bytes, owner="planned-page-workspace"
                )
                owners.add_buffer(buffer)
                scratch_lease = buffer.lease(owner="planned-page-workspace")
                owners.add_lease(scratch_lease)
                scratch = scratch_lease.view("uint8", (tile.workspace_bytes,))
            # Candidate establishes the selected CUDA stream context.
            # Record input/workspace completion before candidate's D2H fence.
            with ExitStack() as uses:
                for lease in leases:
                    uses.enter_context(lease.use_on(stream))
                if scratch_lease is not None:
                    uses.enter_context(scratch_lease.use_on(stream))
                views = TileInputs(tuple(lease.view() for lease in leases), tile)
                kernel_started_ns = monotonic_ns()
                try:
                    kernel_result = kernel(views, out, scratch, tile, stream)
                except BaseException as exc:
                    runtime._record_resource_event(
                        "kernel",
                        object_id=tx.object_id,
                        logical_version=str(tx.base_manifest.generation),
                        transaction_id=tx.transaction_id,
                        tile_id=",".join(str(index) for index in tile.coordinate),
                        start_ns=kernel_started_ns,
                        end_ns=monotonic_ns(),
                        status="failed",
                        reason=type(exc).__name__,
                        metadata={
                            "operation": getattr(kernel, "__name__", type(kernel).__name__),
                            "device": runtime.device_pool.device,
                            "timing_scope": (
                                "host_enqueue" if runtime.device_pool.device.startswith("cuda")
                                else "host_execution"
                            ),
                        },
                    )
                    raise
                kernel_ended_ns = monotonic_ns()
                kernel_ok = kernel_result is None
                runtime._record_resource_event(
                    "kernel",
                    object_id=tx.object_id,
                    logical_version=str(tx.base_manifest.generation),
                    transaction_id=tx.transaction_id,
                    tile_id=",".join(str(index) for index in tile.coordinate),
                    start_ns=kernel_started_ns,
                    end_ns=kernel_ended_ns,
                    status=(
                        "submitted" if runtime.device_pool.device.startswith("cuda") and kernel_ok
                        else "completed" if kernel_ok else "failed"
                    ),
                    reason=None if kernel_ok else "kernel_returned_non_none",
                    metadata={
                        "operation": getattr(kernel, "__name__", type(kernel).__name__),
                        "device": runtime.device_pool.device,
                        "timing_scope": (
                            "host_enqueue" if runtime.device_pool.device.startswith("cuda")
                            else "host_execution"
                        ),
                    },
                )
                if not kernel_ok:
                    raise TypeError("Page kernel must write into output and return None")
        owners.close()
        return tile
    except BaseException as error:
        tx._device_candidate_failed = True
        # Candidate may still own an unfenced output on failure. Its rollback
        # precedes this cleanup. Preserve refs if any release cannot complete.
        try:
            owners.close()
        except BaseException as cleanup:
            tx._device_tile_cleanup = owners
            add_note = getattr(error, "add_note", None)
            if add_note is not None:
                add_note(f"Tile cleanup remains owned: {cleanup}")
        raise


def execute_page_output_plan(tx, plan, kernel, *, stream=None):
    """Preflight and stage all Pages in deterministic order, without commit."""
    _validate(tx, plan)
    try:
        summary = plan.preflight()
        for tile in plan.iter_tiles():
            execute_page_tile(tx, plan, tile.coordinate, kernel, stream=stream)
        return summary
    except BaseException:
        tx._device_candidate_failed = True
        raise
