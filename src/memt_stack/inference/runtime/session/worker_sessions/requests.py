# 请求绑定与提交回执：开始事务、准备请求、推进写入、围栏精确请求 ID。

"""Transaction and per-request binding handlers."""

from memt_stack.inference.protocol import (
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
)
from memt_stack.inference.runtime.config import MAX_TRANSACTION_RECEIPTS
from memt_stack.inference.runtime.session.worker_sessions.types import (
    PreparedRequest,
    Transaction,
)
from memt_stack.inference.runtime.state.registry import state_locked


class RequestBindingMixin:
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
            if (
                txn is None
                or txn.candidate != operation.handle
                or record.state_handle != operation.handle
                or record.incarnation != self.incarnations.get(record.request.session)
                or record.receipt not in txn.receipts
            ):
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
