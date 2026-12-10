# 兼容入口：MemoryRuntime 的实现已按职责拆分到 memory_runtime 子包。

"""Compatibility module re-exporting the composed MemoryRuntime."""

from memt_stack.inference.runtime.execution.memory_runtime import MemoryRuntime
from memt_stack.inference.runtime.residency.events import record_completion

__all__ = ["MemoryRuntime", "record_completion"]
