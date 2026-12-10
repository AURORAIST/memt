# 安装调度器钩子：空闲边界等待、放行与 idle 轮询计时。

"""Install query coalescing hooks on the scheduler class."""

import logging
import math
import time
from functools import wraps

from memt_stack.inference.runtime.execution.query_coalescing.dp import (
    _broadcast_decision,
    _dp_prefill,
    _wait_for_input,
)
from memt_stack.inference.runtime.execution.query_coalescing.local import QueryCoalescer

logger = logging.getLogger(__name__)


def install_query_coalescing(scheduler_class, config):
    native = scheduler_class._get_new_batch_prefill_raw
    if getattr(native, "_memt_query_coalescing", False):
        return
    native_idle = scheduler_class.on_idle

    @wraps(native)
    def prefill(self, prefill_delayer_single_pass, running_batch):
        self._memt_query_wait_deadline = None
        if self.require_mlp_sync:
            return _dp_prefill(
                self, native, config, prefill_delayer_single_pass, running_batch
            )
        policy = getattr(self, "_memt_query_coalescer", None)
        if policy is None:
            policy = self._memt_query_coalescer = QueryCoalescer(config)
        queue = self.waiting_queue
        # Coalesce only at idle boundaries. During decode, admit prefills without
        # an extra scheduler iteration (an iteration can exceed the wait budget).
        bypass = (
            not queue
            or not running_batch.is_empty()
            or running_batch.batch_is_full
            or self.chunked_req is not None
            or bool(getattr(self, "result_queue", ()))
        )
        requests = []
        if not bypass:
            records = (
                self.tp_worker.model_runner.model.memt_runtime.worker_sessions.requests
            )
            for req in queue:
                record = records.get(req.rid)
                if (
                    record is None
                    or record.complete
                    or record.request.operation != "query"
                ):
                    bypass = True
                    break
                requests.append((req.rid, len(req.origin_input_ids)))
        if bypass:
            policy.clear()
        else:
            leader = self.ps.attn_tp_rank == 0
            decision = policy.decide(requests, time.monotonic()) if leader else None
            decision = _broadcast_decision(self, decision)
            if decision["wait"]:
                if leader:
                    self._memt_query_wait_deadline = decision["deadline"]
                return None, running_batch
            release = tuple(rid for rid, _ in requests)
            if leader and policy.last_release != release:
                policy.last_release = release
                logger.info(
                    "MemT query coalescing: reason=%s requests=%d tokens=%d wait_ms=%.3f poll_calls=%d poll_wall_ms=%.3f poll_cpu_ms=%.3f",
                    decision["reason"],
                    decision["requests"],
                    decision["tokens"],
                    decision["elapsed_ms"],
                    policy.poll_calls,
                    policy.poll_wall_ms,
                    policy.poll_cpu_ms,
                )
        return native(self, prefill_delayer_single_pass, running_batch)

    @wraps(native_idle)
    def on_idle(self):
        deadline = getattr(self, "_memt_query_wait_deadline", None)
        self._memt_query_wait_deadline = None
        if (
            deadline is not None
            and self.running_batch.is_empty()
            and not getattr(self, "result_queue", ())
        ):
            remaining_ms = (deadline - time.monotonic()) * 1000
            if remaining_ms > 0:
                # ZMQ poll has integer-ms resolution. Ceil avoids a sub-ms
                # busy loop; actual release can overshoot by rounding and OS
                # scheduling. Peers block in the existing ingress broadcast.
                policy = self._memt_query_coalescer
                wall, cpu = time.perf_counter(), time.process_time()
                _wait_for_input(self, math.ceil(remaining_ms))
                policy.poll_calls += 1
                policy.poll_wall_ms += (time.perf_counter() - wall) * 1000
                policy.poll_cpu_ms += (time.process_time() - cpu) * 1000
        return native_idle(self)

    prefill._memt_query_coalescing = True
    scheduler_class._get_new_batch_prefill_raw = prefill
    scheduler_class.on_idle = on_idle
