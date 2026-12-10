"""Bounded VABP baseline for independent dynamic update Pages."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice

from ...errors import ResourceBudgetExceeded
from ...execution.planning_lease import PlanningLease
from ...execution.ready_window import DeferredReadyWindow
from ..batch.vabp import choose_ready
from ..live.resource_availability import observe_resources


@dataclass(frozen=True)
class UpdateCandidate:
    transition: object
    plan: object
    physical: object
    lease: object = field(default=None, compare=False, repr=False)

    @property
    def coordinate(self):
        return self.transition.coordinate


class _UpdateCandidatePlan:
    def __init__(self, admission, protected=None):
        self.admission = admission
        self.protected = protected
        self.geometry = admission.bound.geometry
        self.sparse_index = self.geometry.sparse_index()

    def tile(self, coordinate):
        transition = self.geometry.transition_at(coordinate, sparse_index=self.sparse_index)
        plan = self.admission.page_plan(transition)
        return UpdateCandidate(transition, plan, self._physical(plan, coordinate))

    def _physical(self, plan, coordinate):
        if self.protected is None:
            return plan.tile(coordinate)
        return plan.tile(coordinate, _metadata_allowance=self.protected.tile_entries)

    def iter_tiles(self):
        for coordinate in self.admission.candidate_coordinates():
            transition = self.geometry.transition_at(coordinate, sparse_index=self.sparse_index)
            if transition.kind in ("MERGE", "PRODUCE"):
                plan = self.admission.page_plan(transition)
                yield UpdateCandidate(transition, plan, self._physical(plan, coordinate))


def _ownership(admission, enabled):
    if not enabled:
        return {}
    def retain(candidate):
        tile = candidate.physical
        transition = candidate.transition
        entries = (1 + len(tile.reads) + 2 * len(tile.input_pages) + len(tile.fragments)
                   + len(transition.writes) + len(transition.preserve)
                   + len(transition.initialize) + len(transition.source_fragments))
        object.__setattr__(candidate, "lease", PlanningLease(admission.runtime, entries))
    def release(candidate):
        if candidate.lease is not None:
            candidate.lease.close()
    return {"retain_tile": retain, "release_tile": release}


def iter_vabp_candidates(admission, *, ready_window=8, drain=None, scratch_layout=None,
                         lease_plans=False, protected=None, available_versions=None):
    """Choose one candidate per completed serial dispatch, with bounded scans.

    No residency discovery outside the canonical window except when the
    entire ready window is blocked. Caller must complete or abort each Tile
    before resuming. Device allocation remains authoritative.
    """
    plan = _UpdateCandidatePlan(admission, protected)
    cursor = DeferredReadyWindow(plan, plan.iter_tiles(), window=ready_window,
                                 reserve=(admission.runtime._try_reserve_planning_entries if protected is None else protected.reserve),
                                 release=(admission.runtime._release_planning_entries if protected is None else protected.release),
                                 **_ownership(admission, lease_plans))
    manager = admission.runtime.device_residency

    def select(candidates):
        manager.reap(wait=False)
        observation = observe_resources(manager)
        eligible = []
        for i, candidate in enumerate(candidates):
            reason = None if protected is not None else observation.obstruction(candidate.physical, admission.output.dtype, scratch_layout)
            if reason is None:
                eligible.append((i, candidate))
        if not eligible:
            raise ResourceBudgetExceeded("All ready update Pages are blocked")

        available = (observation.available_versions if protected is None else
                     observation.valid_versions if available_versions is None else
                     frozenset(available_versions))

        def missing(item):
            return sum(page.byte_length for page in item[1].physical.input_pages
                       if page.page_version_id not in available)

        chosen, _ = choose_ready(eligible, cost=missing, tie_break=lambda item: item[0])
        return chosen[1].coordinate

    try:
        while cursor.ready:
            try:
                coordinate = select(tuple(cursor.ready))
                candidate = cursor.pop_selected(coordinate)
            except ResourceBudgetExceeded as error:
                if drain is not None and drain():
                    continue
                candidate, _ = cursor.scan_after_blocked(select, error)
            try:
                yield candidate
            finally:
                cursor.release_selected(candidate)
            del candidate
            cursor.refill()
    finally:
        cursor.close()


@contextmanager
def _reserved_ledger(runtime, protected=None):
    entries = set()
    try:
        yield entries
    finally:
        (runtime._release_planning_entries if protected is None else protected.release)(len(entries))
        entries.clear()


def iter_evolution_candidates(admission, *, ready_window=8, discovery_limit=16,
                              ledger_limit=256, anchor_period=8, drain=None, scratch_layout=None,
                              lease_plans=False, protected=None, available_versions=None):
    with _reserved_ledger(admission.runtime, protected) as early:
        yield from _iter_evolution_candidates(
            admission, early, ready_window=ready_window,
            discovery_limit=discovery_limit, ledger_limit=ledger_limit,
            anchor_period=anchor_period, drain=drain, scratch_layout=scratch_layout,
            lease_plans=lease_plans, protected=protected,
            available_versions=available_versions,
        )


def _iter_evolution_candidates(admission, early, *, ready_window, discovery_limit,
                               ledger_limit, anchor_period, drain, scratch_layout, lease_plans, protected=None,
                               available_versions=None):
    """Discover resident consumers beyond the declaration-order window.

    Only independent changed Pages are eligible. The bounded early-dispatch
    ledger is drained as the canonical iterator catches up. At its limit,
    discovery pauses and normal VABP continues. No future version prediction.
    """
    for name, value in (("ready_window", ready_window),
                        ("discovery_limit", discovery_limit),
                        ("ledger_limit", ledger_limit),
                        ("anchor_period", anchor_period)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if ready_window == 1:
        yield from iter_vabp_candidates(admission, ready_window=1, drain=drain,
                                        scratch_layout=scratch_layout, lease_plans=lease_plans,
                                        protected=protected, available_versions=available_versions)
        return

    plan = _UpdateCandidatePlan(admission, protected)
    manager = admission.runtime.device_residency
    runtime = admission.runtime
    reserve = runtime._try_reserve_planning_entries if protected is None else protected.reserve
    release = runtime._release_planning_entries if protected is None else protected.release
    legal = admission.coordinate_set
    frontier = None
    rotation = 0
    discovery_versions = ()
    discovery_members = frozenset()
    discovery_charge = 0
    dispatched = 0

    def clear_discovery():
        nonlocal discovery_versions, discovery_members, discovery_charge
        discovery_versions = ()
        discovery_members = frozenset()
        if discovery_charge:
            release(discovery_charge)
            discovery_charge = 0

    def refresh_discovery(members):
        nonlocal discovery_versions, discovery_members, discovery_charge, rotation
        if members == discovery_members:
            return discovery_versions
        clear_discovery()
        # Retained membership and sorted index each contain R identities.
        charge = 2 * len(members)
        if not reserve(charge):
            return ()
        discovery_charge = charge
        try:
            discovery_versions = tuple(sorted(members))
            discovery_members = members
            rotation %= max(1, len(discovery_versions))
        except BaseException:
            clear_discovery()
            raise
        return discovery_versions

    def canonical():
        nonlocal frontier
        for q in admission.candidate_coordinates():
            frontier = q
            if q in early:
                early.remove(q)
                release(1)
                continue
            transition = plan.geometry.transition_at(q, sparse_index=plan.sparse_index)
            if transition.kind in ("MERGE", "PRODUCE"):
                yield plan.tile(q)

    # One slot is reserved for discovery. The retained canonical candidates
    # and a single resident candidate fit within ready_window.
    cursor = DeferredReadyWindow(plan, canonical(), window=ready_window - 1,
                                 reserve=reserve,
                                 release=release,
                                 **_ownership(admission, lease_plans))

    def score(candidate, observation):
        if protected is None and observation.obstruction(candidate.physical, admission.output.dtype, scratch_layout) is not None:
            return None
        available = (observation.available_versions if protected is None else
                     observation.valid_versions if available_versions is None else
                     frozenset(available_versions))
        return sum(p.byte_length for p in candidate.physical.input_pages
                   if p.page_version_id not in available)

    def select(candidates):
        manager.reap(wait=False)
        observation = observe_resources(manager)
        eligible = [(i, c, cost) for i, c in enumerate(candidates)
                    if (cost := score(c, observation)) is not None]
        if not eligible:
            raise ResourceBudgetExceeded("All ready update Pages are blocked")
        chosen, _ = choose_ready(eligible, cost=lambda x: x[2],
                                 tie_break=lambda x: x[0])
        return chosen[1].coordinate

    def locate(version_id):
        # Read only the existing version store; never hold the residency lock
        # while acquiring the metadata lock.
        with runtime._metadata_lock:
            version = runtime.page_version_store.get(version_id)
            key = version.page_key
        locator = getattr(admission.policy, "consumers_of", None)
        if callable(locator):
            return locator(version, admission.bound)
        base = admission.bound.geometry.base
        target = admission.output
        if (key.object_id == admission.bound.handle.object_id
                and base.layout == target.layout
                and base.page_shape == target.page_shape):
            return (key.coordinate,)
        return ()

    try:
        while cursor.ready:
            manager.reap(wait=False)
            observation = observe_resources(manager)
            ranked = [(cost, i) for i, c in enumerate(cursor.ready)
                      if (cost := score(c, observation)) is not None]
            best = min(ranked, default=None)
            force_anchor = dispatched % anchor_period == anchor_period - 1
            if force_anchor and ranked:
                best = min(ranked, key=lambda x: x[1])
            hint_coordinate = None
            hint_cost = None
            if not force_anchor and len(early) < ledger_limit:
                # Reuse the deterministic ordering while membership is unchanged.
                # This cache is only a discovery aid: each selection is still
                # validated against the current resource observation.
                available = (observation.valid_versions if available_versions is None
                              else frozenset(available_versions))
                versions = refresh_discovery(available)
                count = min(discovery_limit, len(versions))
                remaining_probes = discovery_limit
                for i in range(count):
                    version = versions[(rotation + i) % len(versions)]
                    try:
                        coordinates = locate(version)
                        for raw in islice(coordinates, remaining_probes):
                            remaining_probes -= 1
                            q = tuple(raw)
                            if (len(q) != admission.output.rank
                                    or any(type(c) is not int or not 0 <= c < n
                                           for c, n in zip(q, admission.output.page_grid))
                                    or (legal is not None and q not in legal)
                                    or frontier is None or q <= frontier or q in early):
                                continue
                            t = plan.geometry.transition_at(q, sparse_index=plan.sparse_index)
                            if t.kind not in ("MERGE", "PRODUCE"):
                                continue
                            candidate = plan.tile(q)
                            if not any(p.page_version_id == version
                                       for p in candidate.physical.input_pages):
                                del candidate
                                continue
                            cost = score(candidate, observation)
                            if cost is not None and (hint_cost is None or cost < hint_cost):
                                hint_coordinate, hint_cost = q, cost
                            # Keep only the winning coordinate, never a second Tile plan.
                            del candidate
                    except (KeyError, ResourceBudgetExceeded):
                        # Discovery is optional. Stale residency or an oversized
                        # speculative plan must not obstruct canonical progress.
                        pass
                    if remaining_probes == 0:
                        break
                rotation += i + 1 if count else 0
            candidate = None
            if (hint_coordinate is not None and (best is None or hint_cost < best[0])
                    and reserve(1)):
                try:
                    early.add(hint_coordinate)
                    candidate = cursor.retain(plan.tile(hint_coordinate))
                except ResourceBudgetExceeded:
                    early.discard(hint_coordinate)
                    release(1)
                    clear_discovery()
                except BaseException:
                    early.discard(hint_coordinate)
                    release(1)
                    raise
            if candidate is None and best is not None:
                candidate = cursor.pop_selected(cursor.ready[best[1]].coordinate)
            elif candidate is None:
                clear_discovery()
                if drain is not None and drain():
                    continue
                candidate, _ = cursor.scan_after_blocked(
                    select, ResourceBudgetExceeded("All ready update Pages are blocked"))
            # Discovery is optional. Never retain its budget across dispatch
            # when canonical progress or a deferred scan is needed.
            dispatched += 1
            try:
                yield candidate
            finally:
                cursor.release_selected(candidate)
            del candidate
            try:
                cursor.refill()
            except ResourceBudgetExceeded:
                clear_discovery()
                raise
    finally:
        try:
            cursor.close()
        finally:
            clear_discovery()


def iter_update_candidates(admission, *, schedule="fifo", ready_window=8,
                           drain=None, scratch_layout=None, lease_plans=False, protected=None,
                           available_versions=None):
    """Common logical dispatch stream for both device execution depths.

    FIFO preserves canonical order. VABP and VE-VABP share the same
    resource observation and backpressure interface in either executor.
    """
    if schedule == "fifo":
        ownership = _ownership(admission, lease_plans)
        for candidate in _UpdateCandidatePlan(admission, protected).iter_tiles():
            if not lease_plans:
                yield candidate
                continue
            while True:
                try:
                    ownership["retain_tile"](candidate)
                    break
                except ResourceBudgetExceeded:
                    if drain is None or not drain():
                        raise
            try:
                yield candidate
            finally:
                ownership["release_tile"](candidate)
    elif schedule == "vabp":
        yield from iter_vabp_candidates(
            admission, ready_window=ready_window, drain=drain,
            scratch_layout=scratch_layout, lease_plans=lease_plans, protected=protected,
            available_versions=available_versions,
        )
    elif schedule == "ve-vabp":
        yield from iter_evolution_candidates(
            admission, ready_window=ready_window, drain=drain,
            scratch_layout=scratch_layout, lease_plans=lease_plans, protected=protected,
            available_versions=available_versions,
        )
    else:
        raise ValueError("invalid update schedule")
