"""Shared two-slot execution for dynamic updates; no new allocator or streams."""
from ...execution.compute_scope import ScratchLifetimePlan
from ...execution.page_output_pipeline import execute_page_output_pipeline
from ...execution.page_output_plan import BoundSource, PageOutputPlan
from ..update.update_scheduler import iter_update_candidates


class _ChangedPagePlan(PageOutputPlan):
    """Restrict the physical planner to changed target coordinates lazily."""
    def __init__(self, admission):
        self.admission = admission
        self.geometry = admission.bound.geometry
        self.index = self.geometry.sparse_index()
        super().__init__(
            admission.runtime,
            (BoundSource(admission.bound.handle, admission.bound.snapshot),)
            + admission.extra_sources,
            admission.output,
            admission.policy,
        )

    def transition(self, coordinate):
        self.admission.bound._validate()
        return self.geometry.transition_at(coordinate, sparse_index=self.index)

    def tile(self, coordinate):
        if self.admission.coordinate_set is not None and tuple(coordinate) not in self.admission.coordinate_set:
            raise ValueError("coordinate outside declared subset")
        transition = self.transition(coordinate)
        return self.admission.page_plan(transition).tile(coordinate)

    def iter_tiles(self):
        for q in self.admission.candidate_coordinates():
            transition = self.transition(q)
            if transition.kind in ("MERGE", "PRODUCE"):
                yield self.tile(transition.coordinate)


def stage_update_pipeline(tx, admission, kernel, *, stream=None,
                          schedule="fifo", ready_window=8, scratch=None):
    """Stage only changed pages, with optional live VABP and tile-local scratch.

    Transaction geometry must already be prepared. The original pipeline
    owns all in-flight resources, including backpressure retirement.
    """
    if schedule not in ("fifo", "vabp", "ve-vabp"):
        raise ValueError("invalid update pipeline schedule")
    plan = _ChangedPagePlan(admission)
    runtime = admission.runtime
    layout = (None if scratch is None else ScratchLifetimePlan.build(
        scratch.specs, scratch.lifetimes, alignment=runtime.device_pool.alignment))

    def invoke(inputs, output, workspace, tile, stream, *scope):
        transition = plan.transition(tile.coordinate)
        return kernel(inputs, output, workspace, tile, stream, transition, *scope)

    def candidate_source(drain):
        from contextlib import closing

        with closing(iter_update_candidates(
            admission, schedule=schedule, ready_window=ready_window, drain=drain,
            scratch_layout=layout, lease_plans=True,
        )) as candidates:
            for candidate in candidates:
                yield (candidate.physical, candidate.lease)

    return execute_page_output_pipeline(
        tx, plan, invoke, stream=stream,
        candidate_source=candidate_source,
        ready_window=ready_window, scratch=scratch,
    )
