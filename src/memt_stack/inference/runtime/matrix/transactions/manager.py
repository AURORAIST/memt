# 事务准入：同一对象同时只允许一个写入者，并校验 base 根未变化。

"""Transaction admission and lifecycle context managers."""

from contextlib import contextmanager

from memt_stack.inference.runtime.matrix.compatibility import require_compatible
from memt_stack.inference.runtime.matrix.transactions.transaction import UpdateTransaction


class TransactionManager:
    def __init__(self, segments):
        self.segments = segments

    @contextmanager
    def _admit(self, object_id):
        with self.segments._lock:
            if object_id in self.segments.writers:
                raise RuntimeError("Object already has a writer")
            target_base = self.segments.active[object_id]
            self.segments.writers.add(object_id)
        try:
            yield target_base
        finally:
            with self.segments._lock:
                self.segments.writers.discard(object_id)

    @contextmanager
    def _update(self, object_id, base, target_base, plan, owner, request_id=None):
        transaction = UpdateTransaction(
            self.segments,
            object_id,
            base,
            plan,
            owner=owner,
            target_base=target_base,
            request_id=request_id,
        )
        try:
            yield transaction
        finally:
            transaction.close()

    @contextmanager
    def begin(self, object_id, plan, *, consumer=None, owner=None, request_id=None):
        with self._admit(object_id) as target_base:
            with self.segments.snapshot(object_id, consumer=consumer) as base:
                if base is not target_base:
                    raise RuntimeError("Base root changed before write admission")
                with self._update(
                    object_id, base, target_base, plan, owner, request_id
                ) as transaction:
                    yield transaction

    @contextmanager
    def begin_from(
        self, source, object_id, base, plan, *, consumer=None, owner=None,
        request_id=None,
    ):
        """Base a target transaction on a snapshot already owned by the step."""
        with self._admit(object_id) as target_base:
            if source == object_id and base is not target_base:
                raise RuntimeError("Base root changed before write admission")
            if consumer is not None:
                ledger = getattr(self.segments, "_ledger", None)
                try:
                    require_compatible(
                        self.segments.policy,
                        base.compatibility,
                        consumer,
                        ledger=ledger,
                        object_id=object_id,
                    )
                except Exception as error:
                    if ledger is not None:
                        ledger.record_invalidation(object_id, str(error))
                    raise
            with self._update(
                object_id, base, target_base, plan, owner, request_id
            ) as transaction:
                yield transaction
