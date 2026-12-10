"""Joint physical preparation over the existing native GrantGroup.

One required cold window per lane, with optional grant-bound pinned staging.
The runtime execution lock spans preparation, use, and compensation. The
caller still owns its transactions and must commit/rollback independently.
"""
from contextlib import contextmanager
from dataclasses import dataclass

from memt_stack.matrix_memory.errors import ResourceBudgetExceeded

from .residency_authority import assert_hbm_inventory, audit_prepared_windows


@dataclass(frozen=True)
class NativeGroupLane:
    authority: object
    transaction: object
    snapshot: object
    coordinates: tuple
    nbytes: int
    alignment: int
    transfer: object = None
    staging_geometry: tuple = ()
    stream: object = None
    # Optional coordinate -> (head index, launch) mapping for graph transport.
    graph_pages: object = None


def _audit(runtime, group, lanes):
    ledger = group.coordinator.physical
    manager, pool = runtime.device_residency, runtime.device_pool
    windows = tuple(
        (claim, key, window, lane.authority.operation.owner)
        for lane in lanes
        for claim, (key, window) in lane.authority._resources.items()
        if key.pool == "hbm"
    )
    # Verify exact pinned pool identities in addition to the HBM inventory.
    with ledger._lock:
        seen = set()
        for lane in lanes:
            for claim_id, (key, resource) in lane.authority._resources.items():
                if key.pool == "hbm":
                    continue
                claim = ledger._claims.get(claim_id)
                if (key.pool != "host" or key.epoch != runtime.runtime_id
                        or key.extent != str(id(resource)) or key.generation != claim_id
                        or lane.transfer is None
                        or not any(resource is pool for pool in (lane.transfer.inputs, lane.transfer.outputs))
                        or resource._closed or not resource.pin_memory or resource.active_bytes
                        or claim is None or claim.owner != lane.authority.operation.owner
                        or claim.role != "window" or not claim.pinned
                        or claim.state != "active" or claim.grant is not None or claim.holders
                        or claim.nbytes != resource.capacity_bytes or claim.allocation != key
                        or ledger._allocations.get(key) != claim_id or claim_id in seen):
                    raise RuntimeError("untracked native pinned staging")
                seen.add(claim_id)
        if seen != {i for i, claim in ledger._claims.items() if claim.pinned}:
            raise RuntimeError("untracked pinned claims at native group boundary")
    residency = manager._residency_authority
    if residency is not None:
        if residency.coordinator is not group.coordinator:
            raise RuntimeError("foreign residency coordinator")
        outputs = tuple(
            (coordinate, record) for lane in lanes
            for coordinate, record in lane.authority._outputs.items()
        )
        residency.assert_tracked(prepared_windows=windows, prepared_outputs=outputs)
        return
    with manager._lock, ledger._lock, pool._lock:
        if ledger.frozen or manager._records or manager._backed_candidates:
            raise RuntimeError("untracked residency in native group")
        expected, claims = {}, set()
        audit_prepared_windows(runtime, ledger, windows, expected, claims)
        assert_hbm_inventory(runtime, ledger, expected, claims)


def _cleanup(group, lanes):
    """Known pre-launch failure returns resources; unknown work never refunds."""
    c = group.coordinator
    errors = []
    # Detect unknown work before any peer can be cancelled and refunded.
    # A submitted service event is authoritative even if local bookkeeping
    # failed before inserting the corresponding window into _pending.
    if c._group is group:
        for lane in lanes:
            a = lane.authority
            state = group._lanes.get(a.operation)
            if (state is not None and state.state == "started"
                    and (a._pending or any(event[1] is None
                                           for event in state.service.events.values()))):
                group.unknown(a.grant)
                break
    for lane in reversed(lanes):
        a = lane.authority
        if a._done:
            continue
        try:
            if a.grant is None:
                a.compensate_prepared()
                continue
            state = group._lanes[a.operation].state
            if state == "authorized":
                group.cancel(a.grant)
                a.retire()
            elif state == "started" and not a._pending:
                lane.transaction._device_candidate_failed = True
                group.cancel(a.grant)
                a.finish()
                a.retire()
            elif state == "retiring":
                lane.transaction._device_candidate_failed = True
                a.retire()
            else:
                lane.transaction._device_candidate_failed = True
                if state == "started":
                    group.unknown(a.grant)
                # Windows fence DMA and release staging leases before pools close.
                for key, resource in sorted(a._resources.values(),
                                            key=lambda pair: pair[0].pool != "hbm"):
                    resource.close()
                a._release_outputs()
                a._done = True
        except BaseException as exc:
            lane.transaction._device_candidate_failed = True
            errors.append(exc)
            state = group._lanes.get(a.operation)
            if state is not None and state.state in ("started", "retiring"):
                group.unknown(a.grant)
            for claim in (*a._resources, *(record.claim for record in a._outputs.values())):
                if claim in c.physical._claims:
                    c.physical.uncertain(claim)
    if c._group is group and all(lane.state == "selected" for lane in group._lanes.values()):
        if not c.physical.frozen:
            try:
                group.abandon()
            except BaseException as exc:
                errors.append(exc)
    if errors:
        raise BaseExceptionGroup("native group cleanup failed", errors)


@contextmanager
def prepare_native_group(group, lanes):
    """Prepare every real window, audit once, authorize atomically, then yield.

    The caller can start the returned group only after all extents are bound.
    A failed second allocation compensates the first; no implicit sequential
    retry occurs. Keep all execution and settlement inside this context.
    """
    lanes = tuple(lanes)
    if not lanes or tuple(lane.authority.operation for lane in lanes) != group.operations:
        raise ValueError("native lanes must match the selected group order")
    runtime = lanes[0].transaction.runtime
    if any(lane.transaction.runtime is not runtime or lane.authority.group is not group
           or lane.authority.residency is not runtime.device_residency._residency_authority
           or lane.authority._bound or lane.authority._done for lane in lanes):
        raise ValueError("native group requires one runtime and fresh authorities")
    with runtime._execution_lock:
        try:
            _audit(runtime, group, ())
            for lane in lanes:
                lane.transaction._ensure_open()
                lane.authority.validate_source(lane.transaction, lane.snapshot, lane.coordinates)
                lane.authority.prepare_group_window(
                    lane.transaction, lane.coordinates, lane.nbytes, lane.alignment,
                )
            for lane in lanes:
                if lane.transfer is not None:
                    if not lane.authority._prepare_staging(
                        lane.transfer, *lane.staging_geometry, lane.stream,
                        slots=lane.authority.pipeline_depth,
                    ):
                        raise ResourceBudgetExceeded("native group pinned staging unavailable")
            # Required windows/staging first; exclusive resident claims next.
            used_residents = set()
            for lane in lanes:
                lane.authority.bind_group_inputs(used_residents)
            # Deterministic round-robin optional output admission, no eviction.
            coordinates = [iter(sorted(lane.coordinates)) for lane in lanes]
            active = set(range(len(lanes)))
            while active:
                for i in sorted(active):
                    coordinate = next(coordinates[i], None)
                    if coordinate is None:
                        active.remove(i)
                        continue
                    lane = lanes[i]
                    lane.authority.prepare_group_output(lane.transaction, coordinate, lane.alignment)
            _audit(runtime, group, lanes)
            grants = group.authorize({
                lane.authority.operation: lane.authority.authorization_binding() for lane in lanes
            })
            for lane, grant in zip(lanes, grants, strict=True):
                lane.authority.grant = grant
            yield grants
        finally:
            _cleanup(group, lanes)
