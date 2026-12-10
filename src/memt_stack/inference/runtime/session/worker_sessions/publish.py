# 事务发布与中止：校验候选、切换 Published Handle、回收旧状态。

"""Transaction publish/abort handlers."""

from time import perf_counter

from memt_stack.inference.protocol import ReceiptStatus, SessionError, TransactionStatus
from memt_stack.inference.runtime.state.registry import state_locked


class PublishMixin:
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
