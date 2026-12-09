"""Drain MemT ownership in SGLang's existing graceful worker cleanup path."""

import logging
from contextlib import nullcontext
from functools import wraps

import torch

logger = logging.getLogger(__name__)


def install_state_shutdown(scheduler_class):
    original = scheduler_class.release_host_resources
    if getattr(original, "_memt_state_shutdown", False):
        return

    @wraps(original)
    def release(self):
        runtime = getattr(self.tp_worker.model_runner.model, "memt_runtime", None)
        try:
            if runtime is not None:
                self.forward_stream.synchronize()
                device = next(iter(runtime.pool.storage.values())).device
                context = (
                    torch.cuda.stream(self.forward_stream)
                    if device.type == "cuda"
                    else nullcontext()
                )
                with context:
                    runtime.close()
                registry = runtime.worker_sessions.states
                host = registry.host_pool
                logger.info(
                    "MemT state cleanup complete: GPU free=%d/%d Host free=%d/%d retired=%d",
                    runtime.pool.free_slots,
                    runtime.pool.capacity,
                    host.free_slots if host is not None else 0,
                    host.capacity if host is not None else 0,
                    len(registry.reclaimer.retired),
                )
        finally:
            original(self)

    release._memt_state_shutdown = True
    scheduler_class.release_host_resources = release
