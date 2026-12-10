"""Resource planning for changed pages, using the existing PageOutputPlan.

This is read-only admission, not execution or an allocation reservation.
The adapter certifies independence and declares all algorithm-specific reads.
"""
from dataclasses import dataclass, field

from ...core.page_resolver import iter_coordinates
from ...execution.page_output_plan import BoundSource, PageOutputPlan, PagePlanSummary, ReadRegion
from ..live.resource_availability import observe_resources
from ..update.update_compiler import BoundUpdatePlan


class _UpdateReadPolicy:
    def __init__(self, policy, transition):
        self.policy = policy
        self.transition = transition

    def validate_output(self, descriptor):
        self.policy.validate_output(descriptor)

    def read_regions(self, output):
        if output != self.transition.new_region:
            raise ValueError("transition output mismatch")
        # Stream preservation and adapter reads into PageOutputPlan's
        # bounded collector instead of concatenating unbounded tuples.
        for region in self.transition.preserve:
            yield ReadRegion(0, region)
        yield from self.policy.read_regions(output)

    def workspace_bytes(self, output):
        return self.policy.workspace_bytes(output)

    def validate_tile(self, tile):
        validator = getattr(self.policy, 'validate_tile', None)
        if validator is not None:
            validator(tile)


@dataclass(frozen=True)
class UpdateAdmission:
    """Adapter read source 0 is the old destination; extra sources start at 1."""
    bound: BoundUpdatePlan
    policy: object
    extra_sources: tuple = ()
    coordinates: tuple | None = None
    coordinate_set: frozenset | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.bound, BoundUpdatePlan):
            raise TypeError("expected BoundUpdatePlan")
        object.__setattr__(self, "extra_sources", tuple(self.extra_sources))
        if any(not isinstance(s, BoundSource) for s in self.extra_sources):
            raise TypeError("extra sources must be BoundSource")
        self.bound._validate()
        self.policy.validate_output(self.output)
        if self.coordinates is not None:
            geometry = self.bound.geometry
            spec = geometry.spec
            if spec.target != geometry.base or spec.sparse or spec.fill_new:
                raise ValueError("explicit subset requires fixed geometry and dense full-Page writes")
            coords = tuple(tuple(q) for q in self.coordinates)
            if len(set(coords)) != len(coords):
                raise ValueError("duplicate subset coordinate")
            regions = {self.output.page_valid_region(q) for q in coords}
            if regions != set(spec.writes):
                raise ValueError("subset must exactly match declared full-Page writes")
            object.__setattr__(self, 'coordinates', tuple(sorted(coords)))
            object.__setattr__(self, 'coordinate_set', frozenset(coords))

    @property
    def runtime(self):
        return self.bound.handle._runtime

    @property
    def output(self):
        return self.bound.geometry.spec.target

    def candidate_coordinates(self):
        if self.coordinates is not None:
            return iter(self.coordinates)
        return iter_coordinates(*(range(n) for n in self.output.page_grid))

    def page_plan(self, transition):
        self.bound._validate()
        if transition.kind not in ("MERGE", "PRODUCE"):
            raise ValueError("only changed target Pages can execute")
        return PageOutputPlan(
            self.runtime,
            (BoundSource(self.bound.handle, self.bound.snapshot),) + self.extra_sources,
            self.output,
            _UpdateReadPolicy(self.policy, transition),
        )

    def iter_page_plans(self):
        """Yield changed transitions and their existing physical page planners."""
        geometry = self.bound.geometry
        index = geometry.sparse_index()
        for q in self.candidate_coordinates():
            transition = geometry.transition_at(q, sparse_index=index)
            if transition.kind in ("MERGE", "PRODUCE"):
                yield transition, self.page_plan(transition)

    def iter_tiles(self):
        """Only changed target Pages require device working sets."""
        for transition, plan in self.iter_page_plans():
            yield plan.tile(transition.coordinate)

    def preflight(self):
        """Static cold-pool feasibility; no allocation or mutation."""
        count = inputs = outputs = workspace = minimum = 0
        for tile in self.iter_tiles():
            count += 1
            inputs = max(inputs, tile.input_bytes)
            outputs = max(outputs, tile.output_bytes)
            workspace = max(workspace, tile.workspace_bytes)
            minimum = max(minimum, tile.minimum_pool_bytes)
        return PagePlanSummary(count, inputs, outputs, workspace, minimum)

    def obstruction(self, tile, scratch_layout=None):
        """Fresh optimistic observation; executor must still acquire real leases."""
        self.bound._validate()
        return observe_resources(self.runtime.device_residency).obstruction(
            tile, self.output.dtype, scratch_layout
        )
