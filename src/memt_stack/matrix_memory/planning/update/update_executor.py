"""Managed update execution for independent output Pages.

The caller owns the transaction and snapshots. No publication occurs here.
Geometry is prepared privately; changed Pages must be staged before commit.
"""
from contextlib import closing

from ...core.transaction import Transaction
from ...errors import ResourceBudgetExceeded
from ...execution.page_output_executor import execute_page_tile
from ..live.successor_hint import SuccessorHint
from ..update.update_admission import UpdateAdmission


def stage_update(tx, admission, kernel, *, stream=None, schedule="fifo", ready_window=8,
                 successor_hint=None, pipeline_depth=1, scratch=None):
    """Stage changed Pages; leave inherited Pages untouched.

    kernel(inputs, output, workspace, tile, stream, transition) must write
    every output element, honoring declared write and preserve regions,
    without changing inputs or retaining borrowed views. This is a trusted
    adapter contract, not a proof of kernel semantics.
    """
    if type(tx) is not Transaction or not isinstance(admission, UpdateAdmission):
        raise TypeError("expected ordinary Transaction and UpdateAdmission")
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    if schedule not in ("fifo", "vabp", "ve-vabp"):
        raise ValueError("schedule must be fifo, vabp or ve-vabp")
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    if type(pipeline_depth) is not int or pipeline_depth not in (1, 2, 4):
        raise ValueError("pipeline_depth must be 1, 2 or 4")
    if scratch is not None and pipeline_depth < 2:
        raise NotImplementedError("named scratch currently requires the update pipeline")
    with tx.runtime._execution_lock:
        admission.bound.validate_transaction(tx)
        if tx.descriptor != tx.base_descriptor or tx._staged_pages.keys():
            raise ValueError("update execution requires a pristine transaction")
        if successor_hint is not None:
            if not isinstance(successor_hint, SuccessorHint):
                raise TypeError("expected SuccessorHint")
            if not successor_hint.matches(tx, admission.output):
                successor_hint = None
        try:
            summary = admission.preflight()
            target = admission.output
            tx._check_shape_budget(target)
            # No CPU payload assembly: every changed target Page is produced
            # by the same managed candidate path. Old snapshots stay pinned.
            tx._relayout_applied = (target.layout != tx.base_descriptor.layout
                                    or target.page_shape != tx.base_descriptor.page_shape)
            tx.descriptor = target
            tx._successor_hint = successor_hint
            if pipeline_depth == 2:
                from ..update.update_pipeline import stage_update_pipeline
                report = stage_update_pipeline(
                    tx, admission, kernel, stream=stream, schedule=schedule,
                    ready_window=ready_window, scratch=scratch,
                )
                if report.tile_count != summary.tile_count or len(tx._staged_pages.keys()) != summary.tile_count:
                    raise RuntimeError("update pipeline staging coverage mismatch")
                return report
            completed = 0
            from ..update.update_scheduler import iter_update_candidates
            with closing(iter_update_candidates(
                admission, schedule=schedule, ready_window=ready_window, lease_plans=True,
            )) as source:
                for candidate in source:
                    transition, plan, tile = candidate.transition, candidate.plan, candidate.physical
                    reason = admission.obstruction(tile)
                    if reason is not None:
                        raise ResourceBudgetExceeded(
                            f"Update Page {tile.coordinate} blocked: {reason}"
                        )

                    def invoke(inputs, output, workspace, tile, stream):
                        return kernel(inputs, output, workspace, tile, stream, transition)

                    execute_page_tile(tx, plan, transition.coordinate, invoke, stream=stream,
                                      _bound_tile=tile, _planning_lease=candidate.lease)
                    completed += 1
            if completed != summary.tile_count or len(tx._staged_pages.keys()) != completed:
                raise RuntimeError("update staging coverage mismatch")
            return summary
        except BaseException:
            tx._device_candidate_failed = True
            raise
