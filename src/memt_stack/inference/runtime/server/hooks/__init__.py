# 把 MemT 接入 SGLang 的显存池分配、调度器和 tokenizer 进程，在记忆槽与原生 KV cache 之间分配预算。

"""SGLang allocation, scheduler and tokenizer hooks for eager serving.

All source line references below refer to SGLang v0.5.16,
fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1. Importing this package is CPU-safe;
only install_sglang_hooks() and the worker measurements import SGLang.
"""

from memt_stack.inference.runtime.server.hooks.budget import PoolBudget, calculate_budget
from memt_stack.inference.runtime.server.hooks.memory_pool import (
    AllocationStatus,
    install_alloc_memory_pool_hook,
)
from memt_stack.inference.runtime.server.hooks.scheduler import install_scheduler_hooks
from memt_stack.inference.runtime.server.hooks.sglang import install_sglang_hooks
from memt_stack.inference.runtime.server.hooks.tokenizer import install_tokenizer_control

__all__ = [
    "AllocationStatus",
    "PoolBudget",
    "calculate_budget",
    "install_alloc_memory_pool_hook",
    "install_scheduler_hooks",
    "install_sglang_hooks",
    "install_tokenizer_control",
]
