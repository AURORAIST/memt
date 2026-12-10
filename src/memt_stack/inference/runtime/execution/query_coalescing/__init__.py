# 在空闲预填充边界短暂等待，将多个提问合到一批，并协调多进程何时放行。

"""Bounded query coalescing at idle prefill boundaries.

Nano and Pro (no DP attention): the attention-TP leader decides and broadcasts.
Flash (DP attention, attention TP1): ranks exchange observations on the world group.

The request/token targets release a batch; they do not cap the native batch.
Native admission, cancellation, state ownership, and commit execution stay intact.
"""

from memt_stack.inference.runtime.execution.query_coalescing.config import (
    CoalescingConfig,
    config_from_env,
)
from memt_stack.inference.runtime.execution.query_coalescing.dp import dp_decision
from memt_stack.inference.runtime.execution.query_coalescing.install import (
    install_query_coalescing,
)
from memt_stack.inference.runtime.execution.query_coalescing.local import QueryCoalescer

__all__ = [
    "CoalescingConfig",
    "QueryCoalescer",
    "config_from_env",
    "dp_decision",
    "install_query_coalescing",
]
