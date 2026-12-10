"""有界多事务 Grant 组：在既有 StateCoordinator 上提供独立 lane 状态机。"""

from dataclasses import dataclass

from .service_ledger import Grant, ServiceLedger


@dataclass
class _GrantLane:
    service: ServiceLedger
    grant: Grant | None = None
    state: str = "selected"
    cancelled: bool = False


class GrantGroup:
    """Bounded multi-transaction authorization on the existing coordinator.

    A group is explicit and excludes the legacy single-grant API until every
    lane settles. Providers must prepare each lane's actual independent
    extents before authorization. This is a state machine, not a DMA executor.
    Unknown work conservatively quarantines all still-live lanes.
    """

    def __init__(self, coordinator, operations):
        self.coordinator = coordinator
        self.operations = tuple(operations)
        self._lanes = {}
        for op in self.operations:
            service = ServiceLedger(
                coordinator._service.profile,
                max_events=coordinator._service.max_events,
            )
            # Independent event tables, one aggregate tenant accounting map.
            service.totals = coordinator._service.totals
            service.raw = coordinator._service.raw
            self._lanes[op] = _GrantLane(service)

    def _check_group(self):
        c = self.coordinator
        if c._group is not self or c._state != "group":
            raise RuntimeError("stale grant group")

    def _lane(self, grant, *states):
        self._check_group()
        lane = self._lanes.get(grant.operation)
        if lane is None or lane.grant is not grant or lane.state not in states:
            raise RuntimeError("stale group grant or invalid transition")
        return lane

    def validate_selection(self, op):
        c = self.coordinator
        with c._lock:
            self._check_group()
            if (
                c.frozen
                or c.physical.frozen
                or op not in self._lanes
                or self._lanes[op].state != "selected"
            ):
                raise RuntimeError("operation is not a usable group selection")

    def authorize(self, bindings):
        """All-or-nothing authorization; no claim mutation before validation.

        bindings maps every selected Operation to
        (window claims, resident input pairs, candidate claims, revalidated).
        Resident sharing across lanes is deliberately forbidden in this SPI.
        """
        c = self.coordinator
        with c._lock:
            self._check_group()
            if set(bindings) != set(self._lanes):
                raise ValueError(
                    "group authorization requires every selected operation"
                )
            plans = {}
            used = set()
            for op, lane in self._lanes.items():
                self.validate_selection(op)
                windows, inputs, outputs, revalidated = bindings[op]
                if revalidated is not True or lane.grant is not None:
                    raise RuntimeError("selection not valid")
                claims, residents, candidates = c._validate_prepared(
                    op, windows, inputs, outputs
                )
                if used.intersection(claims):
                    raise RuntimeError("group lanes cannot share a physical claim")
                used.update(claims)
                plans[op] = (claims, residents, candidates)
            # Reject orphan prepared resources for selected owners; an abort
            # must account for all allocations associated with these owners.
            owners = {op.owner for op in self._lanes}
            if any(
                claim.owner in owners
                and claim.role in ("window", "candidate")
                and key not in used
                for key, claim in c.physical._claims.items()
            ):
                raise RuntimeError("unbound group prepared claim")
            grants = []
            for op, lane in self._lanes.items():
                claims, residents, candidates = plans[op]
                c._next += 1
                g = Grant(
                    c._next,
                    op,
                    claims,
                    lane.service.profile.cost(op.upper),
                    lane.service.profile.profile_id,
                    residents,
                    candidates,
                )
                lane.service.open(g)
                for key in claims:
                    c.physical._claims[key].grant = g.grant_id
                lane.grant = g
                lane.state = "authorized"
                grants.append(g)
            return tuple(grants)

    def start(self):
        c = self.coordinator
        with c._lock:
            self._check_group()
            if (
                c.frozen
                or c.physical.frozen
                or not self._lanes
                or any(lane.state != "authorized" for lane in self._lanes.values())
            ):
                raise RuntimeError("group not fully authorized")
            for lane in self._lanes.values():
                lane.state = "started"

    def abandon(self):
        """Before authorization only, after all prepared extents compensate."""
        c = self.coordinator
        with c._lock:
            self._check_group()
            if any(lane.state != "selected" for lane in self._lanes.values()):
                raise RuntimeError("group already authorized")
            owners = {op.owner for op in self._lanes}
            if any(
                claim.owner in owners and claim.role in ("window", "candidate")
                for claim in c.physical._claims.values()
            ):
                raise RuntimeError("compensate group prepared claims before abandoning")
            for op in self._lanes:
                self._charge_zero(op.owner.tenant)
            self._lanes.clear()
            self._close()

    def _charge_zero(self, tenant):
        c = self.coordinator
        c._zero[tenant] += 1
        if c._zero[tenant] >= c.max_zero:
            c.frozen = True

    def _close(self):
        self.coordinator._group = None
        self.coordinator._state = "idle"

    def cancel(self, g):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "authorized", "started")
            lane.cancelled = True
            if lane.state == "authorized":
                self._finish(g, lane)
                return True
            return False

    def submit(self, g, seq, upper, *, cleanup=False):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "started")
            if (
                c.physical.frozen
                or lane.service.unknown
                or ((lane.cancelled or c.frozen) and cleanup is not True)
            ):
                raise RuntimeError("no further ordinary group work")
            return lane.service.submit(seq, upper)

    def confirm(self, g, seq, actual):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "started")
            try:
                lane.service.confirm(seq, actual)
                bound, confirmed = lane.service.events[seq]
                if any(a > b for a, b in zip(confirmed, bound)):
                    c.frozen = True
            except BaseException:
                self.unknown(g)
                raise

    def unknown(self, g):
        c = self.coordinator
        with c._lock:
            self._lane(g, "started", "retiring")
            c.frozen = True
            for lane in self._lanes.values():
                lane.service.unknown = True
                lane.state = "unknown"
                if lane.grant is not None:
                    for key in lane.grant.claims:
                        if key in c.physical._claims:
                            c.physical.uncertain(key)

    def finish(self, g, *, fenced):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "started")
            if fenced is not True:
                self.unknown(g)
                raise RuntimeError("group completion not confirmed")
            self._finish(g, lane)

    def _finish(self, g, lane):
        c = self.coordinator
        receipt = lane.service.receipt(lane.cancelled)
        for key in g.claims:
            claim = c.physical._claims[key]
            if claim.state != "active" or claim.holders or claim.grant != g.grant_id:
                raise RuntimeError("group claim cannot retire")
        for key in g.claims:
            claim = c.physical._claims[key]
            claim.grant = None
            if key not in g.resident_claims and key not in g.candidate_claims:
                c.physical.request_retirement(key)
        lane.state = "retiring"
        if receipt.over_bound:
            c.frozen = True

    def settle(self, g):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "retiring")
            for key in g.claims:
                claim = c.physical._claims.get(key)
                if key in g.resident_claims:
                    if claim is None or claim.state != "active" or claim.grant is not None:
                        raise RuntimeError("resident group claim not safely detached")
                elif key in g.candidate_claims:
                    if claim is not None and (
                        claim.state != "active"
                        or claim.role != "candidate"
                        or claim.grant is not None
                    ):
                        raise RuntimeError("candidate group claim not safely detached")
                elif claim is not None:
                    raise RuntimeError("group window not actually retired")
            receipt = lane.service.receipt(lane.cancelled)
            lane.service.settle(receipt)
            tenant = g.operation.owner.tenant
            c.deficit[tenant] -= receipt.credits
            if receipt.credits:
                c._zero[tenant] = 0
            else:
                self._charge_zero(tenant)
            if receipt.over_bound:
                c.frozen = True
            del self._lanes[g.operation]
            if not self._lanes:
                self._close()
            return receipt
