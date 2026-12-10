# 记忆运行时组合根：构造、准入、指标、逐层执行、矩阵路径与收尾。

"""MemoryRuntime composition root."""

from memt_stack.inference.runtime.execution.memory_runtime.admission import AdmissionMixin
from memt_stack.inference.runtime.execution.memory_runtime.construction import (
    ConstructionMixin,
)
from memt_stack.inference.runtime.execution.memory_runtime.finish import FinishMixin
from memt_stack.inference.runtime.execution.memory_runtime.forward import ForwardMixin
from memt_stack.inference.runtime.execution.memory_runtime.matrix import MatrixMixin
from memt_stack.inference.runtime.execution.memory_runtime.metrics import MetricsMixin


class MemoryRuntime(
    ConstructionMixin,
    AdmissionMixin,
    MetricsMixin,
    ForwardMixin,
    MatrixMixin,
    FinishMixin,
):
    pass


__all__ = ["MemoryRuntime"]
