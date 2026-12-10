"""Run trusted adapters through declared regions and bounded scratch leases."""

from memt_stack.inference.runtime.matrix.execution.bindings import (
    MatrixBatchBindings,
    MatrixBindings,
)
from memt_stack.inference.runtime.matrix.execution.completion import (
    DeferredCompletion,
    ImmediateCompletion,
)
from memt_stack.inference.runtime.matrix.execution.runtime import MatrixRuntime
from memt_stack.inference.runtime.matrix.execution.step import MatrixStep
from memt_stack.inference.runtime.matrix.window import WindowBindings

# 兼容拆分前模块内的私有名。
_ImmediateCompletion = ImmediateCompletion
_DeferredCompletion = DeferredCompletion

__all__ = [
    "DeferredCompletion",
    "ImmediateCompletion",
    "MatrixBatchBindings",
    "MatrixBindings",
    "MatrixRuntime",
    "MatrixStep",
    "WindowBindings",
]
