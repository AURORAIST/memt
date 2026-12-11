"""Worker control operations run between forwards, after the forward stream fence.

Tokenizer admission validates external input. Forward consumes prepared records;
unknown/retired request IDs are inert, including requests still being aborted by
the native scheduler. Published state is never a writer's destination: a commit
writes its final state back into its transaction's private candidate slot.
"""

from dataclasses import dataclass, field

from memt_sglang.protocol import (
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_sglang.runtime.config import MAX_TRANSACTION_RECEIPTS


@dataclass
class Transaction:
    id: str
    slot: int
    receipts: dict = field(default_factory=dict)
    has_memory: bool = False


@dataclass
class PreparedRequest:
    request: MemoryRequest
    slot: int  # Query: the published slot. Commit: the transaction slot.
    complete: bool = False
    receipt: str | None = None
    native_req: object | None = None
    forward_applied: bool = False
    native_completed: bool = False
    native_succeeded: bool | None = None


class WorkerSessions:
    def __init__(self, pool):
        self.pool = pool
        self.transactions = {}
        self.requests = {}
        self.latest = {}
        self.memory_read = {}
        self.has_memory = {}

    def create(self, session, source=None, *, memory_read=True):
        if session in self.pool.sessions:
            raise SessionError("Session already exists")
        self.pool.ensure(session, source=source)
        self.memory_read[session] = memory_read
        self.has_memory[session] = (
            self.has_memory[source] if source is not None else False
        )

    def require(self, session):
        if session not in self.pool.sessions:
            # Distinct class: the service drops its tokenizer entry only for
            # this error, so it must not be reported for a session that exists.
            raise UnknownSessionError("Unknown session; create_session first")

    def has_active_request(self, session):
        return any(
            record.request.session == session for record in self.requests.values()
        )

    def set_memory_read(self, session, enabled):
        self.require(session)
        if session in self.transactions or self.has_active_request(session):
            raise SessionError("Reading policy requires an idle session")
        self.memory_read[session] = enabled

    def _copy(self, source, destination):
        for storage in self.pool.storage.values():
            storage[destination].copy_(storage[source])

    def begin(self, session, transaction):
        self.require(session)
        if session in self.transactions:
            if self.transactions[session].id == transaction:
                return
            raise SessionError("Session already has a transaction")
        if len(self.transactions) >= self.pool.max_commits:
            raise CapacityError("Transaction capacity exhausted")
        slot = self.pool.take_slot()
        self._copy(self.pool.sessions[session], slot)
        self.transactions[session] = Transaction(
            transaction, slot, has_memory=self.has_memory[session]
        )

    def transaction(self, session, transaction):
        self.require(session)
        value = self.transactions.get(session)
        if value is None or value.id != transaction:
            raise SessionError("Unknown transaction")
        return value

    def prepare(self, rid, transaction=None, *, receipt=None):
        request = MemoryRequest.from_rid(rid)
        receipt = receipt or request.nonce
        self.require(request.session)
        if self.has_active_request(request.session):
            raise SessionError("Session has an active request")
        slot = self.pool.sessions[request.session]
        if request.operation == "commit":
            transaction_state = self.transaction(request.session, transaction)
            if len(transaction_state.receipts) >= MAX_TRANSACTION_RECEIPTS:
                raise CapacityError(
                    f"Publish or abort after {MAX_TRANSACTION_RECEIPTS} requests"
                )
            if receipt in transaction_state.receipts:
                raise SessionError(
                    "Commit nonce already used; inspect transaction status"
                )
            slot = transaction_state.slot
            transaction_state.receipts[receipt] = ReceiptStatus.PENDING
        self.requests[rid] = PreparedRequest(request, slot, receipt=receipt)

    def bind_native_request(self, rid, native_req):
        """Bind the SGLang Req object to its already-prepared Memory context."""
        record = self.requests.get(rid)
        if record is None:
            raise SessionError("Native request has no prepared Memory context")
        if native_req.rid != rid:
            raise SessionError("Native Req ID does not match PreparedRequest ID")
        if record.native_req is not None and record.native_req is not native_req:
            raise SessionError("PreparedRequest is already bound to another Req")
        record.native_req = native_req
        return record

    def advance(self, rid, count):
        """Record successful candidate writes; this is not Request completion."""
        record = self.requests[rid]
        if (
            record.request.operation != "commit"
            or record.complete
            or count != record.request.length
        ):
            raise RuntimeError("Commit must finish in exactly one forward")
        record.complete = True
        record.forward_applied = True
        transaction_state = self.transactions[record.request.session]
        transaction_state.has_memory = True

    def complete_native_request(self, rid, native_req, *, success):
        """Settle a Memory receipt only when its native SGLang Req is terminal."""
        record = self.requests.get(rid)
        if record is None:
            # The control-plane fence may already have retired this request.
            return
        if record.native_req is not native_req:
            raise SessionError("Native completion does not own this Memory request")
        if record.native_completed:
            if record.native_succeeded != success:
                raise SessionError("Native Request completion changed after settlement")
            return
        record.native_completed = True
        record.native_succeeded = success
        if record.request.operation == "commit":
            transaction_state = self.transactions[record.request.session]
            transaction_state.receipts[record.receipt] = (
                ReceiptStatus.APPLIED
                if success and record.forward_applied
                else ReceiptStatus.ABORTED
            )

    def fence(self, session, rid=None):
        """Retire exact IDs; late native steps become no-ops.

        A commit retired before its forward never wrote the transaction slot. Its
        receipt becomes aborted, so the transaction can no longer be published.
        """
        for key, record in list(self.requests.items()):
            if record.request.session != session or (rid is not None and key != rid):
                continue
            del self.requests[key]
            if record.request.operation == "commit":
                receipt_state = self.transactions[session].receipts[record.receipt]
                if receipt_state != ReceiptStatus.APPLIED or not record.native_succeeded:
                    self.transactions[session].receipts[record.receipt] = (
                        ReceiptStatus.ABORTED
                    )

    def validate_publish(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        if self.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if any(
            value != ReceiptStatus.APPLIED
            for value in transaction_state.receipts.values()
        ):
            raise SessionError("Transaction has incomplete/aborted requests")
        return transaction_state

    def publish(self, session, transaction):
        transaction_state = self.validate_publish(session, transaction)
        old = self.pool.sessions[session]
        self.pool.sessions[session] = transaction_state.slot
        self.has_memory[session] = transaction_state.has_memory
        self.pool.return_slot(old)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.PUBLISHED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]

    def abort(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        self.fence(session)
        self.pool.return_slot(transaction_state.slot)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.ABORTED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]

    def status(self, session):
        self.require(session)
        transaction_state = self.transactions.get(session)
        if transaction_state is not None:
            return {
                "transaction": transaction_state.id,
                "status": TransactionStatus.OPEN,
                "receipts": dict(transaction_state.receipts),
                "has_memory": self.has_memory[session],
            }
        return {
            **self.latest.get(session, {"status": TransactionStatus.IDLE}),
            "has_memory": self.has_memory[session],
        }

    def reset(self, session, *, close=False):
        if close and session not in self.pool.sessions:
            # A close whose acknowledgement was lost is retried against a worker
            # that already applied it. Repeating the request must reach the same
            # state, not raise: the tokenizer cannot distinguish "never applied"
            # from "applied, reply dropped", and refusing here left the session
            # unrecoverable and its slot reserved for the process lifetime.
            return
        self.require(session)
        self.fence(session)
        if session in self.transactions:
            self.abort(session, self.transactions[session].id)
        for storage in self.pool.storage.values():
            storage[self.pool.sessions[session]].zero_()
        self.latest.pop(session, None)
        self.has_memory[session] = False
        if close:
            self.pool.release(session)
            self.memory_read.pop(session, None)
            self.has_memory.pop(session, None)
