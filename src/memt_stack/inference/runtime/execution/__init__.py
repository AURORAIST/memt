# 模型前向执行：逐层记忆读写、CUDA Graph 实验与查询批次优化。
# 所有模块都假设调用方已完成准入并持有有效租约。

"""Model-forward execution and opt-in CUDA graph experiments.

- ``executor``: the eager baseline step lifecycle (read/write per layer).
- ``decode_graph``/``prefill_graph``/``memory_graph``: graph capture gates and
  read-only memory nodes.
- ``graph_ownership``/``graph_stats``: static buffer ownership and counters.
- ``decode_overlap``/``query_chunks``/``query_coalescing``: scheduling policy.
- ``flash_prefill``/``stable_c4``: Flash/DeepSeek-specific graph support.
"""

from memt_stack.inference.runtime.execution.executor import MemoryRuntime

__all__ = ["MemoryRuntime"]
