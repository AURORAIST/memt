# 在工作进程内把请求绑定到逻辑记忆，跟踪提交回执，并通过切换 Handle 发布候选状态。

"""Worker control operations run between forwards, after the forward stream fence.

Tokenizer admission validates external input. Forward consumes prepared records;
unknown/retired request IDs are inert, including requests still being aborted by
the native scheduler. Published state is never a writer's destination: a commit
writes its final state back into its transaction's private candidate slot.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from time import perf_counter

from memt_stack.inference.protocol import (
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    StaleSessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_stack.inference.runtime.config import MAX_TRANSACTION_RECEIPTS
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.state.registry import StateRegistry, state_locked
from memt_stack.inference.runtime.state.types import StateHandle
from memt_stack.inference.runtime.tracing import RuntimeTracer


@dataclass
class Transaction:
    id: str
    candidate: StateHandle
    base_published: StateHandle
    base_version: int
    receipts: dict = field(default_factory=dict)
    receipt_lengths: dict = field(default_factory=dict)
    base_generation: int = 0
    state: str = "OPEN"


@dataclass
class PreparedRequest:
    request: MemoryRequest
    state_handle: StateHandle  # Query: Published. Commit: private Candidate.
    complete: bool = False
    receipt: str | None = None
    incarnation: str | int | None = None


class WorkerSessions:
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
    def begin(self, session, transaction):
        self.require(session)
        if self.has_active_request(session):
            raise SessionError("Session has an active request")
        if session in self.transactions:
            if self.transactions[session].id == transaction:
                return
            raise SessionError("Session already has a transaction")
        if len(self.transactions) >= self.pool.max_commits:
            raise CapacityError("Transaction capacity exhausted")
        published = self.sessions[session]
        base_version = self.states.resolve(published).content_version
        generation = self.published_generations[session]
        incarnation = self.incarnations[session]
        # The first commit initializes this destination from Published.
        # Later commits continue from its confirmed contents.
        tenant_id = self.states.resolve(published).tenant_id
        candidate = (
            self.states.create_destination(base_version) if tenant_id is None
            else self.states.create_destination(base_version, tenant_id=tenant_id)
        )
        try:
            self.require(session)
            if (
                self.sessions[session] != published
                or self.published_generations[session] != generation
                or self.incarnations[session] != incarnation
                or self.states.resolve(published).content_version != base_version
            ):
                raise SessionError(
                    "Published state changed while beginning transaction"
                )
            self.transactions[session] = Transaction(
                transaction,
                candidate,
                published,
                base_version,
                base_generation=generation,
            )
            # A new transaction supersedes the terminal receipt of an older
            # transaction, including an explicitly reused transaction ID.
            self.latest.pop(session, None)
            self.metrics.increment("memt_transaction_begun_total")
        except BaseException:
            self.states.reclaimer.retire(candidate)
            raise

    @state_locked
    def transaction(self, session, transaction):
        self.require(session)
        value = self.transactions.get(session)
        if value is None or value.id != transaction:
            raise SessionError("Unknown transaction")
        return value

    @state_locked
    def prepare(self, rid, transaction=None, *, receipt=None):
        request = MemoryRequest.from_rid(rid)
        receipt = receipt or request.nonce
        self.require(request.session)
        previous = self.requests.get(rid)
        if previous is not None:
            if (
                previous.receipt != receipt
                or previous.incarnation != self.incarnations[request.session]
            ):
                raise SessionError("Request ID belongs to a different operation")
            if request.operation == "commit":
                txn = self.transaction(request.session, transaction)
                if previous.state_handle != txn.candidate:
                    raise SessionError("Request ID belongs to another transaction")
            return
        if self.has_active_request(request.session):
            raise SessionError("Session has an active request")
        handle = self.sessions[request.session]
        if request.operation == "commit":
            transaction_state = self.transaction(request.session, transaction)
            if len(transaction_state.receipts) >= MAX_TRANSACTION_RECEIPTS:
                raise CapacityError(
                    f"Publish or abort after {MAX_TRANSACTION_RECEIPTS} requests"
                )
            if receipt in transaction_state.receipts:
                if (
                    transaction_state.receipts[receipt] == ReceiptStatus.APPLIED
                    and transaction_state.receipt_lengths[receipt] == request.length
                ):
                    self.requests[rid] = PreparedRequest(
                        request,
                        transaction_state.candidate,
                        complete=True,
                        receipt=receipt,
                        incarnation=self.incarnations[request.session],
                    )
                    return
                raise SessionError("Commit nonce is pending or aborted")
            handle = transaction_state.candidate
            self.states.resolve(handle)
            transaction_state.receipts[receipt] = ReceiptStatus.PENDING
            transaction_state.receipt_lengths[receipt] = request.length
            self.metrics.increment("memt_commit_prepared_total")
        else:
            self.states.resolve(handle)
        try:
            self.requests[rid] = PreparedRequest(
                request,
                handle,
                receipt=receipt,
                incarnation=self.incarnations[request.session],
            )
        except BaseException:
            if request.operation == "commit":
                transaction_state.receipts.pop(receipt, None)
                transaction_state.receipt_lengths.pop(receipt, None)
            raise

    @state_locked
    def commit_source(self, rid):
        """Use Published once, then accumulate against the confirmed Candidate."""
        request = self.requests[rid]
        txn = self.transactions[request.request.session]
        candidate = self.states.resolve(txn.candidate)
        return txn.base_published if candidate.destination else txn.candidate

    @state_locked
    def validate_advance(self, rid, count, *, operation=None):
        record = self.requests.get(rid)
        if record is None:
            raise SessionError("Request has been fenced")
        self.validate_incarnation(record.request.session, record.incarnation)
        if (
            record.complete
            or record.request.operation != "commit"
            or count != record.request.length
        ):
            raise RuntimeError("Commit must finish in exactly one forward")
        transaction_state = self.transactions.get(record.request.session)
        if transaction_state is None:
            raise SessionError("Transaction has been aborted")
        if record.state_handle != transaction_state.candidate:
            raise SessionError("Commit does not refer to the current candidate")
        if transaction_state.receipts.get(record.receipt) != ReceiptStatus.PENDING:
            raise SessionError("Commit receipt is not pending")
        if operation is None:
            self.states.resolve(record.state_handle)
        else:
            self.states.validate_write(record.state_handle, operation)

    @state_locked
    def advance(self, rid, count, *, operation=None):
        """Acknowledge a successful write before marking its receipt APPLIED."""
        self.validate_advance(rid, count, operation=operation)
        record = self.requests[rid]
        transaction_state = self.transactions[record.request.session]
        self.states.mark_commit_applied(record.state_handle, operation=operation)
        record.complete = True
        transaction_state.receipts[record.receipt] = ReceiptStatus.APPLIED

    @state_locked
    def invalidate_forward_receipts(self, writes):
        """Make a failed coordinated forward permanently unpublishable.

        A prior acknowledgement may have updated private candidate metadata.
        Revoking its receipt does not claim that physical writes were undone.
        The ordinary abort/fence path still owns candidate retirement.
        """
        bindings = []
        for rid, operation in writes.items():
            record = self.requests.get(rid)
            if record is None or record.request.operation != "commit":
                raise SessionError("Failed forward lost its prepared write")
            txn = self.transactions.get(record.request.session)
            if (txn is None or txn.candidate != operation.handle
                    or record.state_handle != operation.handle
                    or record.incarnation != self.incarnations.get(record.request.session)
                    or record.receipt not in txn.receipts):
                raise SessionError("Failed forward lost its transaction binding")
            bindings.append((record, txn))
        for record, txn in bindings:
            txn.receipts[record.receipt] = ReceiptStatus.ABORTED
            # No late scheduler step may replay this failed request.
            record.complete = True

    @state_locked
    def fence(self, session, rid=None):
        """Retire exact IDs; late native steps become no-ops.

        A commit retired before its forward never wrote the transaction slot. Its
        receipt becomes aborted, so the transaction can no longer be published.
        """
        for key, record in list(self.requests.items()):
            if record.request.session != session or (rid is not None and key != rid):
                continue
            if self.retire_prepared is not None:
                self.retire_prepared(key)
            del self.requests[key]
            if record.request.operation == "commit" and not record.complete:
                self.transactions[session].receipts[record.receipt] = (
                    ReceiptStatus.ABORTED
                )

    @state_locked
    def published(self, session, transaction):
        latest = self.latest.get(session, {})
        return (
            latest.get("transaction") == transaction
            and latest.get("status") == TransactionStatus.PUBLISHED
        )

    @state_locked
    def publish_decision(self, session, transaction):
        """Journal payload identifying what the group is about to publish."""
        transaction_state = self.transaction(session, transaction)
        return {
            "base_handle": transaction_state.base_published.state_id,
            "base_version": transaction_state.base_version,
            "receipts": [
                [receipt, str(status)]
                for receipt, status in sorted(transaction_state.receipts.items())
            ],
        }

    @state_locked
    def prepare_publish(self, session, transaction):
        if self.published(session, transaction):
            return ("published", transaction)
        transaction_state = self.transaction(session, transaction)
        if self.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if any(
            value != ReceiptStatus.APPLIED
            for value in transaction_state.receipts.values()
        ):
            raise SessionError("Transaction has incomplete/aborted requests")
        old = self.sessions[session]
        current = self.states.resolve(old)
        if old != transaction_state.base_published:
            raise SessionError("Published state changed during transaction")
        if self.published_generations[session] != transaction_state.base_generation:
            raise SessionError("Published generation changed during transaction")
        if current.content_version != transaction_state.base_version:
            raise SessionError("Published state version changed during transaction")
        candidate = self.states.resolve(transaction_state.candidate)
        if candidate.content_version == transaction_state.base_version:
            # A destination holds no content until a commit or import writes it.
            raise SessionError("Transaction has no written candidate to publish")
        return (
            old.state_id,
            transaction_state.candidate.state_id,
            transaction_state.base_version,
            candidate.content_version,
            candidate.has_memory,
            tuple(sorted(transaction_state.receipts.items())),
        )

    @state_locked
    def commit_publish(self, session, transaction):
        self.prepare_publish(session, transaction)
        if session not in self.transactions:
            return None
        transaction_state = self.transaction(session, transaction)
        transaction_state.state = "PUBLISHING"
        old = self.sessions[session]
        self.sessions[session] = transaction_state.candidate
        self.published_generations[session] += 1
        # Finalize logical publication before reclaiming old storage. A failed
        # cleanup must not leave a published candidate open for Abort to release.
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.PUBLISHED,
            "receipts": dict(transaction_state.receipts),
        }
        transaction_state.state = "PUBLISHED"
        del self.transactions[session]
        return old

    @state_locked
    def publish(self, session, transaction):
        start = perf_counter()
        with self.tracer.span(
            "memt.publish",
            session=session,
            transaction=transaction,
            status="publishing",
        ):
            self.prepare_publish(session, transaction)
            old = self.commit_publish(session, transaction)
            if old is not None:
                self.states.reclaimer.retire(old)
        self.metrics.increment("memt_publish_total")
        self.metrics.observe_ms(
            "memt_publish_milliseconds", (perf_counter() - start) * 1e3
        )

    @state_locked
    def abort(self, session, transaction):
        published = self.latest.get(session, {})
        if (
            published.get("transaction") == transaction
            and published.get("status") == TransactionStatus.PUBLISHED
        ):
            raise SessionError("Transaction already published")
        if (
            published.get("transaction") == transaction
            and published.get("status") == TransactionStatus.ABORTED
        ):
            return
        transaction_state = self.transaction(session, transaction)
        transaction_state.state = "ABORTING"
        self.fence(session)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.ABORTED,
            "receipts": dict(transaction_state.receipts),
        }
        transaction_state.state = "ABORTED"
        del self.transactions[session]
        self.states.reclaimer.retire(transaction_state.candidate)
        self.metrics.increment("memt_abort_total")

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
