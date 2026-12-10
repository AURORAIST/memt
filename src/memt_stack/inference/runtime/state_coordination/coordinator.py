"""Single outstanding state grant with deficit-based tenant selection."""

from threading import RLock

from .group import GrantGroup
from .identifiers import ReaderLease, integer
from .physical_ledger import PhysicalLedger
from .service_ledger import Grant, ServiceLedger


class StateCoordinator:
    """One outstanding state grant. Readiness/snapshot facts from trusted caller.

    Call choose with the complete eligible set (independent of deficit), prepare
    actual window allocations, revalidate readiness, authorize, then start.
    No locks are held across provider IO; cancellation and start are serialized.
    Unknown work or cleanup fails closed; recovery is deliberately not implicit.
    """
    def __init__(self, budgets, quotas, profile, *, quantum, max_cost, pinned_bytes=0,
                 max_events=4096, max_candidates=4096, max_zero=8):
        self._lock = RLock()
        self.physical = PhysicalLedger(
            budgets, quotas, pinned_bytes=pinned_bytes, lock=self._lock,
        )
        self._service = ServiceLedger(profile, max_events=max_events)
        self.quantum = integer(quantum, 1)
        self.max_cost = integer(max_cost, 1)
        self.max_candidates = integer(max_candidates, 1)
        self.max_zero = integer(max_zero, 1)
        self.deficit = dict.fromkeys(self.physical.tenants, 0)
        self.active = set()
        self._zero = dict.fromkeys(self.physical.tenants, 0)
        self._selected = None
        self._grant = None
        self._reader_leases = {}
        self._next = 0
        self._state = "idle"
        self._cancelled = False
        self._group = None
        self.frozen = False

    def choose_group(self, operations):
        """Explicit opt-in: at most two independent native-update selections.

        The caller supplies the complete eligible set; positive effective
        deficit is required for each selection, with no second refill.
        No provider IO runs under this lock.
        """
        with self._lock:
            if self._state != "idle" or self.frozen or self.physical.frozen:
                raise RuntimeError("coordinator blocked")
            ops = []
            for op in operations:
                if len(ops) >= self.max_candidates:
                    raise RuntimeError("candidate budget exhausted")
                if op.owner.provider != "native-update":
                    raise ValueError("group accepts only native updates")
                ops.append(op)
            if len({op.operation_id for op in ops}) != len(ops):
                raise ValueError("duplicate group operation")
            if len({op.owner.worker_epoch for op in ops}) > 1:
                raise ValueError("group requires one worker epoch")
            first = self.choose(ops)
            if first is None:
                return None
            effective = dict(self.deficit)
            effective[first.owner.tenant] -= self._service.profile.cost(first.upper)
            remaining = [
                op
                for op in ops
                if op.owner.transaction != first.owner.transaction
                and (op.owner.tenant, op.owner.session)
                != (first.owner.tenant, first.owner.session)
                and effective[op.owner.tenant] > 0
            ]
            second = min(
                remaining,
                key=lambda op: (op.sequence, op.owner.tenant, op.operation_id),
                default=None,
            )
            self._group = GrantGroup(
                self, (first,) if second is None else (first, second)
            )
            self._selected = None
            self._state = "group"
            return self._group

    def choose(self, operations):
        with self._lock:
            if self.frozen or self.physical.frozen or self._state != "idle":
                raise RuntimeError("coordinator blocked")
            ops = []
            for op in operations:
                if len(ops) >= self.max_candidates:
                    raise RuntimeError("candidate budget exhausted")
                if op.owner.tenant not in self.deficit:
                    raise ValueError("unknown tenant")
                upper = self._service.profile.cost(op.upper)
                if not 1 <= upper <= self.max_cost:
                    raise ValueError("invalid operation work bound")
                ops.append(op)
            active = {o.owner.tenant for o in ops}
            for t in self.active - active:
                self.deficit[t] = min(0, self.deficit[t])
            self.active = active
            if not active:
                return None
            m = max(self.deficit[t] for t in active)
            if m <= 0:
                k = 1 + (-m) // self.quantum
                for t in active:
                    self.deficit[t] += k * self.quantum
            self._selected = min((o for o in ops if self.deficit[o.owner.tenant] > 0),
                                 key=lambda o: (o.sequence, o.owner.tenant, o.operation_id))
            self._state = "selected"
            return self._selected

    def validate_selection(self, op):
        with self._lock:
            if self._state != "selected" or self._selected != op or self.frozen or self.physical.frozen:
                raise RuntimeError("operation is not the current usable selection")

    def abandon(self, op):
        with self._lock:
            if self._state != "selected" or self._selected != op:
                raise RuntimeError("not selected")
            if any(c.owner == op.owner and c.role == "window"
                   for c in self.physical._claims.values()):
                raise RuntimeError("compensate prepared windows before abandoning")
            t = op.owner.tenant
            self._zero[t] += 1
            if self._zero[t] >= self.max_zero:
                self.frozen = True
            self._selected = None
            self._state = "idle"

    def _validate_prepared(self, op, claims, resident_inputs, candidate_outputs):
        claims = tuple(claims)
        if len(set(claims)) != len(claims):
            raise ValueError("duplicate claim")
        for key in claims:
            c = self.physical._claims[key]
            if (
                c.owner != op.owner
                or c.state != "active"
                or c.role != "window"
                or c.grant is not None
                or c.holders
            ):
                raise RuntimeError("invalid prepared window")
        resident_inputs = tuple(resident_inputs)
        resident_claims = tuple(key for _, key in resident_inputs)
        if resident_inputs and op.owner.provider != "native-update":
            raise RuntimeError("only native update may bind resident inputs")
        candidate_outputs = tuple(candidate_outputs)
        all_claims = claims + resident_claims + candidate_outputs
        if len(set(all_claims)) != len(all_claims):
            raise ValueError("duplicate grant claim")
        if candidate_outputs and op.owner.provider != "native-update":
            raise RuntimeError("only native update may bind candidate outputs")
        for key in candidate_outputs:
            c = self.physical._claims[key]
            if (
                c.owner != op.owner
                or c.state != "active"
                or c.role != "candidate"
                or c.pool != "hbm"
                or c.grant is not None
                or c.holders
            ):
                raise RuntimeError("invalid candidate output")
        for version_id, key in resident_inputs:
            c = self.physical._claims[key]
            if (
                c.state != "active"
                or c.role != "resident"
                or c.pool != "hbm"
                or c.grant is not None
                or (c.holders and op.owner.provider != "native-query-resident")
                or c.owner.tenant != op.owner.tenant
                or c.owner.worker_epoch != op.owner.worker_epoch
                or c.owner.provider != "page-residency"
                or c.owner.state_incarnation != version_id
            ):
                raise RuntimeError("invalid update resident input")
        if op.upper[0] and not any(
            self.physical._claims[k].pool == "hbm" for k in claims
        ):
            raise RuntimeError("GPU work requires a prepared HBM window")
        return all_claims, resident_claims, candidate_outputs

    def authorize(
        self, op, claims, *, revalidated, resident_inputs=(), candidate_outputs=()
    ):
        with self._lock:
            if (
                self._state != "selected"
                or self._selected != op
                or revalidated is not True
                or self.physical.frozen
                or self.frozen
            ):
                raise RuntimeError("selection not valid")
            all_claims, resident_claims, candidate_outputs = self._validate_prepared(
                op,
                claims,
                resident_inputs,
                candidate_outputs,
            )
            self._next += 1
            g = Grant(
                self._next,
                op,
                all_claims,
                self._service.profile.cost(op.upper),
                self._service.profile.profile_id,
                resident_claims,
                candidate_outputs,
            )
            self._service.open(g)
            for key in all_claims:
                self.physical._claims[key].grant = g.grant_id
            self._grant = g
            self._state = "authorized"
            self._cancelled = False
            return g

    def candidate_is_authorized(self, claim_id, owner):
        """Check exact live candidate ownership in the single or group path.

        A started lane may drain previously submitted work after cancellation;
        an authorized, retiring, settled or unknown lane may not hand off a
        candidate. This check never changes physical ownership.
        """
        with self._lock:
            claim = self.physical._claims.get(claim_id)
            if (
                claim is None
                or claim.owner != owner
                or claim.pool != "hbm"
                or claim.role != "candidate"
                or claim.state != "active"
                or claim.grant is None
            ):
                return False
            if self._state == "started":
                grants = (self._grant,)
            elif self._state == "group" and self._group is not None:
                grants = tuple(
                    lane.grant
                    for lane in self._group._lanes.values()
                    if lane.state == "started"
                )
            else:
                return False
            return any(
                g is not None
                and g.grant_id == claim.grant
                and g.operation.owner == owner
                and claim_id in g.candidate_claims
                for g in grants
            )

    def authorize_resident(self, op, claim, *, version_id, revalidated):
        """Borrow exactly one immutable resident extent for a fenced Grant.

        Only the trusted residency adapter may attest the pinned version.
        Upload is a separate operation owned by the replica itself. Query
        grants can read only a same-tenant, same-worker immutable extent.
        """
        with self._lock:
            self.validate_selection(op)
            c = self.physical._claims[claim]
            if (
                revalidated is not True
                or c.state != "active"
                or c.role != "resident"
                or c.pool != "hbm"
                or c.grant is not None
                or c.owner.tenant != op.owner.tenant
                or c.owner.worker_epoch != op.owner.worker_epoch
                or c.owner.state_incarnation != version_id
                or c.owner.provider != "page-residency"
                or op.scope != version_id
            ):
                raise RuntimeError("invalid resident grant binding")
            if op.owner.provider == "page-residency":
                if (
                    op.owner != c.owner
                    or any(op.upper[i] for i in (0, 2, 4, 5, 6, 7))
                    or op.upper[1] + op.upper[3] != c.nbytes
                ):
                    raise RuntimeError("invalid resident upload bound")
            elif op.owner.provider == "native-query-resident":
                if not op.upper[0] or any(op.upper[1:]):
                    raise RuntimeError("resident query may charge only compute")
            else:
                raise RuntimeError("resident grant provider not supported")
            self._next += 1
            g = Grant(
                self._next,
                op,
                (claim,),
                self._service.profile.cost(op.upper),
                self._service.profile.profile_id,
                (claim,),
            )
            if op.owner.provider == "native-query-resident":
                lease = ReaderLease(
                    f"grant-reader-{g.grant_id}",
                    claim,
                    g.grant_id,
                    op.owner,
                    version_id,
                )
                self.physical.register_readers((lease,))
                self._reader_leases[g.grant_id] = lease.lease_id
            else:
                c.grant = g.grant_id
            self._service.open(g)
            self._grant = g
            self._state = "authorized"
            self._cancelled = False
            return g

    def _check(self, g, *states):
        if g is not self._grant or self._state not in states:
            raise RuntimeError("stale grant or invalid transition")

    def start(self, g):
        with self._lock:
            self._check(g, "authorized")
            if self.frozen or self.physical.frozen:
                raise RuntimeError("coordinator blocked")
            lease_id = self._reader_leases.get(g.grant_id)
            if lease_id is not None:
                self.physical.activate_reader(lease_id)
            self._state = "started"

    def cancel(self, g):
        with self._lock:
            self._check(g, "authorized", "started")
            self._cancelled = True
            if self._state == "authorized":
                self._finish(g, before_start=True)
                return True  # no work could have started
            return False  # caller must still fence all submitted work

    def submit(self, g, seq, upper, *, cleanup=False):
        with self._lock:
            self._check(g, "started")
            if self.physical.frozen or self._service.unknown or ((self._cancelled or self.frozen) and cleanup is not True):
                raise RuntimeError("no further ordinary work")
            return self._service.submit(seq, upper)

    def confirm(self, g, seq, actual):
        with self._lock:
            self._check(g, "started")
            try:
                self._service.confirm(seq, actual)
                bound, confirmed = self._service.events[seq]
                if any(a > b for a, b in zip(confirmed, bound)):
                    self.frozen = True
            except BaseException:
                self.unknown(g)
                raise

    def unknown(self, g):
        with self._lock:
            self._check(g, "started", "retiring")
            self._service.unknown = True
            self.frozen = True
            reader_id = self._reader_leases.get(g.grant_id)
            if reader_id is not None:
                self.physical.mark_reader_unknown(reader_id)
            for key in g.claims:
                if key in self.physical._claims and key not in g.resident_claims:
                    self.physical.uncertain(key)

    def finish(self, g, *, fenced):
        with self._lock:
            self._check(g, "started")
            if fenced is not True:
                self.unknown(g)
                raise RuntimeError("completion not confirmed")
            self._finish(g, fence_confirmed=True)

    def _finish(self, g, *, before_start=False, fence_confirmed=False):
        receipt = self._service.receipt(self._cancelled)
        reader_id = self._reader_leases.get(g.grant_id)
        for key in g.claims:
            c = self.physical._claims[key]
            is_reader_claim = reader_id is not None and key in g.resident_claims
            if (
                c.state != "active"
                or (c.holders and not is_reader_claim)
                or (is_reader_claim and c.grant is not None)
                or (not is_reader_claim and c.grant != g.grant_id)
            ):
                raise RuntimeError("grant claim cannot safely detach")
        if reader_id is not None:
            self.physical.release_reader(
                reader_id,
                before_start=before_start,
                fence_confirmed=fence_confirmed,
            )
            del self._reader_leases[g.grant_id]
        for key in g.claims:
            c = self.physical._claims[key]
            if c.grant == g.grant_id:
                c.grant = None
            if key not in g.resident_claims and key not in g.candidate_claims:
                self.physical.request_retirement(key)
        self._state = "retiring"
        if receipt.over_bound:
            self.frozen = True

    def settle(self, g):
        with self._lock:
            self._check(g, "retiring")
            if g.grant_id in self._reader_leases:
                raise RuntimeError("resident reader lease not safely released")
            for key in g.claims:
                if key in g.resident_claims:
                    c = self.physical._claims.get(key)
                    if c is None or c.state != "active" or c.grant is not None:
                        raise RuntimeError("resident grant not safely detached")
                elif key in g.candidate_claims:
                    candidate = self.physical._claims.get(key)
                    if candidate is not None and (
                        candidate.state != "active"
                        or candidate.role != "candidate"
                        or candidate.grant is not None
                    ):
                        raise RuntimeError("candidate grant not safely detached")
                elif key in self.physical._claims:
                    raise RuntimeError("window not actually retired")
            receipt = self._service.receipt(self._cancelled)
            self._service.settle(receipt)
            t = g.operation.owner.tenant
            self.deficit[t] -= receipt.credits
            self._zero[t] = 0 if receipt.credits else self._zero[t] + 1
            if receipt.over_bound or self._zero[t] >= self.max_zero:
                self.frozen = True
            self._grant = self._selected = None
            self._state = "idle"
            return receipt

    def backing_snapshot(self, runtime):
        """Compare real backing occupancy to coordination commitments.

        Keep provider I/O outside the coordinator lock. Global observations
        are diagnostic, not invented tenant allocations or admission tickets.
        """
        actual = runtime.backing_accounting()
        accounting = self.physical.snapshot()
        return {
            "observed": actual,
            "entitlements": accounting,
            "tenant_backing_enforced": runtime.disk_store._backing_authority is self.physical,
            "allocator_hard_limits_enforced": actual["tenants"] is not None,
        }

    def snapshot(self):
        with self._lock:
            effective = dict(self.deficit)
            if self._grant is not None:
                effective[self._grant.operation.owner.tenant] -= self._grant.upper_credits
            groups = {}
            unknown = self._service.unknown
            if self._group is not None:
                for op, lane in self._group._lanes.items():
                    effective[op.owner.tenant] -= self._service.profile.cost(op.upper)
                    groups[op.operation_id] = {
                        "grant_id": None if lane.grant is None else lane.grant.grant_id,
                        "state": lane.state,
                        "pending_events": dict(lane.service.events),
                        "cancelled": lane.cancelled,
                    }
                    unknown |= lane.service.unknown
            return dict(
                deficit=dict(self.deficit),
                effective=effective,
                active=frozenset(self.active),
                service=dict(self._service.totals),
                raw=dict(self._service.raw),
                pending_events=dict(self._service.events),
                unknown=unknown,
                state=self._state,
                frozen=self.frozen or self.physical.frozen,
                group=groups,
            )
