"""Public update orchestration, separate from the low-level stage executor."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from uuid import uuid4

from ...adapters.contract import OperatorDescriptor
from ...adapters.update import UpdateExecutionOptions, build_update_operator
from ...core.runtime import MemoryHandle
from ...errors import ResourceBudgetExceeded
from ...execution.page_output_plan import BoundSource
from ..live.successor_hint import SuccessorHint
from ..update.update_admission import UpdateAdmission
from ..update.update_compiler import compile_snapshot_update
from ..update.update_executor import stage_update


@dataclass(frozen=True)
class UpdateResult:
    commit: object
    execution: object


class _UpdateOwners:
    """Keep failed owners reachable; release input pins only after rollback."""
    def __init__(self):
        self.tx = None
        self.snapshots = []

    def close(self):
        if self.tx is not None:
            if not self.tx._closed:
                self.tx.rollback()
            self.tx = None
        while self.snapshots:
            self.snapshots[-1].close()
            self.snapshots.pop()


@contextmanager
def _managed_owners(runtime):
    key = uuid4().hex
    owner = _UpdateOwners()
    # Register before any resource acquisition. Runtime.close sees the
    # blocker even during acquisition or an interrupted cleanup.
    with runtime._metadata_lock:
        runtime._ensure_open()
        runtime._pending_update_cleanup[key] = owner
    try:
        yield owner
    except BaseException as error:
        try:
            owner.close()
        except BaseException as cleanup:
            add_note = getattr(error, "add_note", None)
            if add_note is not None:
                add_note(f"Update cleanup {key} remains pending: {cleanup}")
        else:
            with runtime._metadata_lock:
                del runtime._pending_update_cleanup[key]
        raise
    else:
        # Successful execution performs explicit cleanup before returning.
        # A failure there leaves the registered owner for recovery.
        if owner.tx is None and not owner.snapshots:
            with runtime._metadata_lock:
                del runtime._pending_update_cleanup[key]


@contextmanager
def _planning_declaration(runtime, spec, coordinates=()):
    """Charge retained declaration and subset identities during managed staging.

    This does not claim to bound Python heap bytes or allocations inside
    adapter callbacks before they return their declarations.
    """
    count = len(spec.writes) + len(spec.sparse) + 2 * len(coordinates)
    if not runtime._try_reserve_planning_entries(count):
        raise ResourceBudgetExceeded("Update declaration exceeds planning metadata budget")
    try:
        yield
    finally:
        runtime._release_planning_entries(count)


def execute_update(runtime, handle, operator, *, sources=(), options=None,
                   successor_regions=None, stream=None):
    """Execute one ordinary destination transaction and commit on success.

    Source 0 is the destination base, followed by explicit extra sources.
    Repeated objects share one snapshot. No implicit retry after failure.
    """
    if not isinstance(operator, OperatorDescriptor) or operator.kind != "update":
        raise TypeError("expected update OperatorDescriptor")
    options = UpdateExecutionOptions() if options is None else options
    if not isinstance(options, UpdateExecutionOptions):
        raise TypeError("expected UpdateExecutionOptions")
    sources = tuple(sources)
    if operator.input_count != 1 + len(sources):
        raise ValueError("operator input count includes destination base")
    for h in (handle,) + sources:
        if not isinstance(h, MemoryHandle) or h._runtime is not runtime:
            raise ValueError("all handles must belong to this Runtime")
    with runtime._execution_lock, _managed_owners(runtime) as owners:
        with runtime._metadata_lock:
            runtime._ensure_open()
            for h in (handle,) + sources:
                h._ensure_open()
            tx = owners.tx = handle.begin_transaction()
            snapshots = {handle.object_id: tx.base_snapshot}
            for h in sources:
                if h.object_id not in snapshots:
                    snap = h.snapshot()
                    owners.snapshots.append(snap)
                    snapshots[h.object_id] = snap
            extra = tuple(BoundSource(h, snapshots[h.object_id]) for h in sources)
            descriptors = tuple(b.handle.descriptor(b.snapshot) for b in extra)
        spec, policy, kernel = build_update_operator(
            operator, tx.base_descriptor, descriptors
        )
        policy.bind_scratch(options.scratch, runtime.device_pool.alignment)
        with _planning_declaration(runtime, spec):
            bound = compile_snapshot_update(spec, handle, tx.base_snapshot)
            admission = UpdateAdmission(bound, policy, extra)
            hint = (None if successor_regions is None else
                    SuccessorHint.for_update(bound, successor_regions))
            if options.protected_window:
                from ..batch.completion import stage_protected_update
                report = stage_protected_update(tx, admission, kernel, stream=stream,
                                                options=options, successor_hint=hint)
            else:
                report = stage_update(
                    tx, admission, kernel, stream=stream, schedule=options.schedule,
                    ready_window=options.ready_window, pipeline_depth=options.pipeline_depth,
                    scratch=options.scratch, successor_hint=hint,
                )
        commit = tx.commit()
        # Never report an already published update as an execution failure
        # solely because cleanup failed. Keep the remaining owners registered.
        try:
            owners.close()
        except Exception as cleanup:
            commit = replace(commit, cleanup_errors=tuple(commit.cleanup_errors) + (
                f"managed update cleanup pending: {type(cleanup).__name__}: {cleanup}",
            ))
        return UpdateResult(commit, report)


def stage_bound_pages(tx, spec, policy, kernel, *, sources=(), options=None, stream=None,
                      coordinates=None):
    """Stage a fixed-geometry full-Page subset in a caller-owned transaction.

    Unlike execute_update, this never commits. Layer barriers remain under
    the caller's control; repeated staging calls may overwrite previously
    staged payloads (e.g. a cross-object pre-copy). All reads refer to frozen
    snapshots, never the private staged state.
    """
    from ...core.transaction import Transaction
    from ..update.update_pipeline import stage_update_pipeline

    if type(tx) is not Transaction:
        raise TypeError("expected ordinary Transaction")
    options = UpdateExecutionOptions(pipeline_depth=2) if options is None else options
    if not isinstance(options, UpdateExecutionOptions):
        raise ValueError("expected UpdateExecutionOptions")
    if tx._completion is not None and not options.protected_window:
        raise ValueError("reserved updates do not support the legacy subset pipeline")
    if not options.protected_window and options.pipeline_depth != 2:
        raise ValueError("bound page staging requires depth 2")
    with tx.runtime._execution_lock:
        tx._ensure_open()
        try:
            if spec.target != tx.base_descriptor or tx.descriptor != tx.base_descriptor:
                raise ValueError("bound page staging requires fixed geometry")
            bound = compile_snapshot_update(spec, tx.handle, tx.base_snapshot)
            if coordinates is None:
                coordinates = tuple(
                    tuple(start // width for start, width in zip(region.starts, spec.target.page_shape))
                    for region in spec.writes
                )
            coordinates = tuple(coordinates)
            with _planning_declaration(tx.runtime, spec, coordinates):
                admission = UpdateAdmission(bound, policy, tuple(sources), tuple(coordinates))
                if options.protected_window:
                    if tx._completion is None:
                        raise ValueError("protected subset staging requires a transaction-wide reservation")
                    from ..batch.completion import stage_protected_update
                    return stage_protected_update(tx, admission, kernel, stream=stream, options=options)
                return stage_update_pipeline(
                    tx, admission, kernel, stream=stream, schedule=options.schedule,
                    ready_window=options.ready_window, scratch=options.scratch,
                )
        except BaseException:
            tx._device_candidate_failed = True
            raise
