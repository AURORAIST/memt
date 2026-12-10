# 工作会话的生命周期：创建、化身校验、查询与重置/关闭。

"""Session lifecycle, identity and query handlers."""

from collections import OrderedDict

from memt_stack.inference.protocol import (
    CapacityError,
    SessionError,
    StaleSessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.state.registry import StateRegistry, state_locked
from memt_stack.inference.runtime.state.types import StateHandle
from memt_stack.inference.runtime.tracing import RuntimeTracer


class SessionLifecycleMixin:
    def __init__(self, pool, *, host_pool=None, metrics=None, tracer=None, tenant_resolver=None):
        self.pool = pool
        if tenant_resolver is not None and not callable(tenant_resolver):
            raise TypeError("tenant_resolver must be a trusted worker callable")
        self._tenant_resolver = tenant_resolver
        self.retire_prepared = None
        self.metrics = metrics or RuntimeMetrics()
        self.tracer = tracer or RuntimeTracer()
        self.states = StateRegistry(pool, host_pool=host_pool)
        self._state_lock = self.states._state_lock
        self.sessions: dict[str, StateHandle] = {}
        self.incarnations = {}
        self.retired_incarnations: dict[str, set] = {}
        self.published_generations = {}
        self.closing = set()
        self._next_incarnation = 0
        self.transactions = {}
        self.requests = {}
        self.latest = {}
        self.memory_read = {}
        # LRU order for capacity eviction; the worker control layer touches a
        # session on every control action it observes.
        self.access_order = OrderedDict()

    def access(self, session):
        """Mark ``session`` as recently used for capacity eviction."""
        if session not in self.sessions:
            return
        self.access_order[session] = None
        self.access_order.move_to_end(session)

    @state_locked
    def create(self, session, source=None, *, memory_read=True, incarnation=None):
        if incarnation is not None and incarnation in self.retired_incarnations.get(
            session, ()
        ):
            # A recovered group must never adopt the incarnation it fenced out.
            raise StaleSessionError("Stale session incarnation")
        if session in self.sessions:
            raise SessionError("Session already exists")
        if session in self.closing:
            raise SessionError("Session is closing")
        if len(self.sessions) >= self.pool.max_sessions:
            raise CapacityError("MemT session capacity exhausted")
        tenant_id = None if self._tenant_resolver is None else self._tenant_resolver(session)
        if self._tenant_resolver is not None and (not isinstance(tenant_id, str) or not tenant_id):
            raise SessionError("Session has no trusted tenant identity")
        self.states._validate_tenant(tenant_id)
        if source is not None:
            self.require(source)
            if self.states.resolve(self.sessions[source]).tenant_id != tenant_id:
                raise SessionError("Cross-tenant state clone is forbidden")
        handle = (
            self.states.clone(self.sessions[source])
            if source is not None
            else self.states.create_empty(materialize=False, tenant_id=tenant_id)
        )
        try:
            self._next_incarnation += 1
            self.incarnations[session] = (
                incarnation if incarnation is not None else self._next_incarnation
            )
            self.published_generations[session] = 0
            self.memory_read[session] = memory_read
            self.sessions[session] = handle
            self.metrics.increment(
                "memt_session_created_total", cloned=int(source is not None)
            )
        except BaseException as error:
            self.sessions.pop(session, None)
            self.memory_read.pop(session, None)
            self.incarnations.pop(session, None)
            self.published_generations.pop(session, None)
            try:
                self.states.reclaimer.retire(handle)
            except BaseException as cleanup:
                error.add_note(f"State cleanup remains owned: {cleanup}")
            raise

    @state_locked
    def validate_incarnation(self, session, incarnation):
        if session not in self.sessions:
            if incarnation is not None and incarnation in self.retired_incarnations.get(
                session, ()
            ):
                # The worker holds nothing for a fenced incarnation, so the
                # service must drop its entry exactly as for an absent session.
                raise StaleSessionError("Stale session incarnation")
            raise UnknownSessionError("Unknown session; create_session first")
        if incarnation is not None and self.incarnations.get(session) != incarnation:
            raise StaleSessionError("Stale session incarnation")

    @state_locked
    def fence_incarnations(self):
        """Retire every live incarnation before a group rebuild drops them."""
        for session, incarnation in self.incarnations.items():
            self.retired_incarnations.setdefault(session, set()).add(incarnation)

    @state_locked
    def require(self, session):
        if session not in self.sessions:
            # Distinct class: the service drops its tokenizer entry only for
            # this error, so it must not be reported for a session that exists.
            raise UnknownSessionError("Unknown session; create_session first")
        if session in self.closing:
            raise SessionError("Session is closing")

    @state_locked
    def has_active_request(self, session):
        return any(
            record.request.session == session for record in self.requests.values()
        )

    @state_locked
    def set_memory_read(self, session, enabled):
        self.require(session)
        if session in self.transactions or self.has_active_request(session):
            raise SessionError("Reading policy requires an idle session")
        self.memory_read[session] = enabled

    @state_locked
    def status(self, session):
        if session in self.closing:
            return {
                "status": "closing",
                "receipts": {},
                "has_memory": self.states.inspect(self.sessions[session]).has_memory,
            }
        self.require(session)
        has_memory = self.states.resolve(self.sessions[session]).has_memory
        transaction_state = self.transactions.get(session)
        if transaction_state is not None:
            return {
                "transaction": transaction_state.id,
                "status": TransactionStatus.OPEN,
                "receipts": dict(transaction_state.receipts),
                "has_memory": has_memory,
            }
        return {
            **self.latest.get(session, {"status": TransactionStatus.IDLE}),
            "has_memory": has_memory,
        }

    @state_locked
    def reset(self, session, *, close=False):
        if close and session not in self.sessions:
            self.states.reclaimer.poll(raise_errors=True)
            return
        if session not in self.closing:
            self.require(session)
        elif not close:
            raise SessionError("Session is closing")
        # Reserve an independent EMPTY record before changing the current session.
        replacement = None if close else self.states.create_empty(
            materialize=False, tenant_id=self.states.inspect(self.sessions[session]).tenant_id,
        )
        if close:
            self.closing.add(session)
        try:
            self.fence(session)
            if session in self.transactions:
                txn = self.transactions.pop(session)
                self.latest[session] = {
                    "transaction": txn.id,
                    "status": TransactionStatus.ABORTED,
                    "receipts": dict(txn.receipts),
                }
                self.states.reclaimer.retire(txn.candidate)
            published = self.sessions[session]
            if close:
                # Retire first: a cleanup failure keeps the CLOSING tombstone
                # retryable instead of forgetting the published handle.
                self.states.reclaimer.retire(published)
                del self.sessions[session]
                self.memory_read.pop(session, None)
                self.incarnations.pop(session, None)
                self.published_generations.pop(session, None)
            else:
                self.sessions[session] = replacement
                self.published_generations[session] += 1
            self.latest.pop(session, None)
            if not close:
                self.states.reclaimer.retire(published)
        except BaseException:
            if replacement is not None and self.sessions.get(session) != replacement:
                self.states.reclaimer.retire(replacement)
            raise
        finally:
            if close and session not in self.sessions:
                self.closing.discard(session)
                self.metrics.increment("memt_session_closed_total")
