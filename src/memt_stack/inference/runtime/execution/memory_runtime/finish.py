# 步骤收尾：提交写入、发布回执、释放驻留并支持外部存储的清理重试。

"""Forward completion and runtime shutdown."""

from contextlib import nullcontext

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.rank.forward import abort_failed_commits
from memt_stack.inference.runtime.state.registry import state_locked


def _record_completion(pool):
    # 通过 executor 兼容模块解析，保持既有监控/测试对该路径的补丁生效。
    from memt_stack.inference.runtime.execution import executor

    return executor.record_completion(pool)


class FinishMixin:
    @state_locked
    def finish(self, success: bool) -> None:
        if self.plan is None:
            raise SessionError("No active memory step")
        if self.external_storage and self._external_cleanup_pending:
            # A previous cleanup failure is not permission to rerun commit.
            if success:
                raise SessionError("External cleanup pending; call finish(False) to retry cleanup")
            return self._cleanup_external(cancel=self._external_cleanup_cancel)
        with self.tracer.span("memt.step.finish", success=success, status="finishing"):
            try:
                return self._finish(success)
            finally:
                # 纯查询请求不会经过 commit/rollback 采样点，因此在每次
                # forward 收尾补一次节流采样。
                self._maybe_sample_matrix_resources()

    def _finish(self, success: bool) -> None:
        if self.ranks.size == 1:
            return self._finish_local(success)
        self.ranks.ensure_ready("forward completion")
        sessions = self.worker_sessions
        transactions = [
            (s.request.session, sessions.transactions[s.request.session].id)
            for s in self.plan.samples
            if s.request.operation == "commit"
        ]
        try:
            self._finish_local(success)
        except SessionError:
            if transactions:
                for session, transaction in transactions:
                    self.ranks.decide(
                        "abort",
                        session=session,
                        transaction=transaction,
                        payload={
                            "reason": "forward failed",
                            "receipts": [
                                [receipt, str(status)]
                                for receipt, status in sorted(
                                    sessions.transactions[session].receipts.items()
                                )
                            ],
                        },
                    )
                self.ranks.run(
                    "abort failed commits",
                    lambda: abort_failed_commits(self, transactions),
                    decided=True,
                )
            raise

    def _finish_local(self, success):
        context = (
            nullcontext()
            if self._execution_stream is None
            else torch.cuda.stream(self._execution_stream)
        )
        with context:
            return self._finish_on_stream(success)

    def _commit_receipts(self):
        """Acknowledgements grouped per transaction, in agreed plan order."""
        grouped = {}
        for sample in self.plan.samples:
            if sample.request.operation != "commit":
                continue
            request = self.worker_sessions.requests[sample.request.rid]
            key = (
                sample.request.session,
                self.worker_sessions.transactions[sample.request.session].id,
            )
            grouped.setdefault(key, []).append([request.receipt, "applied"])
        return [
            (session, transaction, sorted(receipts))
            for (session, transaction), receipts in grouped.items()
        ]

    def _finish_on_stream(self, success):
        if self.external_storage:
            return self._finish_external(success)
        completion = None

        def prepare():
            nonlocal completion
            if not success:
                raise SessionError("Model forward failed")
            if self.plan.samples and self._layers != self.pool.storage.keys():
                raise SessionError("Not all memory layers executed")
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.validate_advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                        operation=self._write_operations[sample.request.rid],
                    )
            if self._write_operations or self._matrix_step is not None:
                completion = _record_completion(self.pool)
                if self._write_operations:
                    completion.synchronize()
            if self._matrix_step is not None:
                # Write operations synchronize the completion above; avoid a
                # second full-stream fence in the generic commit path.
                self._matrix_step.commit(
                    completion, fenced=bool(self._write_operations)
                )

        def acknowledge():
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                        operation=self._write_operations[sample.request.rid],
                    )

        try:
            if self.ranks.size == 1 and not success:
                return
            self.ranks.run("forward completion", prepare)
            if self._write_operations:
                for session, transaction, receipts in self._commit_receipts():
                    self.ranks.decide(
                        "commit receipts",
                        session=session,
                        transaction=transaction,
                        payload={"receipts": receipts},
                    )
                self.ranks.run("commit receipts", acknowledge, decided=True)
        finally:
            try:
                for operation in self._write_operations.values():
                    record = self.worker_sessions.states.inspect(operation.handle)
                    if record.pending == operation:
                        self.worker_sessions.states.fail_write(
                            operation.handle, operation
                        )
            finally:
                try:
                    if self._residency_lease is not None:
                        if completion is None:
                            completion = _record_completion(self.pool)
                        self.residency.release(self._residency_lease, completion)
                finally:
                    self._clear_step(completion)

    def _finish_external(self, success):
        """Publish only private candidates, then acknowledge their receipts."""
        try:
            if not success and self.coordinated_batch:
                self.worker_sessions.invalidate_forward_receipts(self._write_operations)
            if success:
                if self.plan.samples and self._layers != self.pool.storage.keys():
                    raise SessionError("Not all memory layers executed")
                for sample in self.plan.samples:
                    if sample.request.operation == "commit":
                        self.worker_sessions.validate_advance(
                            sample.request.rid, sample.stop - sample.start,
                            operation=self._write_operations[sample.request.rid],
                        )
                self._external_completion = _record_completion(self.pool)
                self._external_completion.synchronize()
                if self._matrix_step is not None:
                    self._matrix_step.commit(self._external_completion, fenced=True)
                for sample in self.plan.samples:
                    if sample.request.operation == "commit":
                        self.worker_sessions.advance(
                            sample.request.rid, sample.stop - sample.start,
                            operation=self._write_operations[sample.request.rid],
                        )
        except BaseException as error:
            self._external_cleanup_pending = True
            # No receipt from a failed joint forward may remain publishable,
            # even if a preceding candidate already acknowledged its write.
            if self.coordinated_batch:
                try:
                    self.worker_sessions.invalidate_forward_receipts(
                        self._write_operations
                    )
                except BaseException as invalidation:
                    error.add_note(
                        f"Failed forward receipt invalidation: {invalidation}"
                    )
            try:
                self._cleanup_external(cancel=False)
            except BaseException as cleanup:
                error.add_note(f"External forward cleanup remains owned: {cleanup}")
            raise
        self._external_cleanup_pending = True
        self._cleanup_external(cancel=False)

    def _cleanup_external(self, *, cancel):
        # Keep step/pin references until each cleanup operation has succeeded.
        # A failed fence must never release storage or retry a committed write.
        if not cancel:
            if self._external_completion is None:
                context = (
                    nullcontext() if self._execution_stream is None
                    else torch.cuda.stream(self._execution_stream)
                )
                with context:
                    self._external_completion = _record_completion(self.pool)
            self._external_completion.synchronize()
        if self._matrix_step is not None:
            self._matrix_step.close()
            self._matrix_step = None
        for rid, operation in tuple(self._write_operations.items()):
            record = self.worker_sessions.states.inspect(operation.handle)
            if record.pending == operation:
                if cancel:
                    self.worker_sessions.states.cancel_write(operation.handle, operation)
                else:
                    self.worker_sessions.states.fail_write(operation.handle, operation)
            del self._write_operations[rid]
        if self._residency_lease is not None:
            # Already fenced, or the forward never began. No deferred GPU work
            # can reference these logical pins.
            self.residency.cancel(self._residency_lease)
            self._residency_lease = None
        self._clear_step()
        self._external_completion = None
        self._external_cleanup_pending = False
        self._external_cleanup_cancel = False

    def _clear_step(self, completion=None):
        matrix_step = self._matrix_step
        self._matrix_step = None
        if matrix_step is not None:
            matrix_step.close(completion)
        for adapter in self._matrix_adapters.values():
            adapter.discard_tiled_output()
        self.plan = None
        self._execution_stream = None
        self._layers.clear()
        self._prepared_groups = {}
        self._resolved_states = {}
        self._write_operations = {}
        self._residency_lease = None
        # Matrix rollback releases candidate ownership after residency unpins.
        # Retry retirement now that both ownership layers have closed.
        self.residency.poll()

    @state_locked
    def close(self):
        """Normal worker shutdown; a failed drain retains all remaining owners."""
        if self._owned_matrix_closed:
            return
        if self.plan is not None:
            raise SessionError("Cannot close a runtime during a model forward")
        self.residency.drain()
        for session in tuple(self.worker_sessions.sessions):
            self.worker_sessions.reset(session, close=True)
        registry = self.worker_sessions.states
        registry.reclaimer.poll(raise_errors=True)
        for handle in tuple(registry.records):
            registry.release(handle)
        self.residency.close()
        if self._matrix_bridge is not None:
            self._matrix_bridge.collect()
        device = next(iter(self.pool.storage.values())).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        if self._owned_matrix_runtime is not None:
            self._owned_matrix_runtime.close()
            self._owned_matrix_closed = True
