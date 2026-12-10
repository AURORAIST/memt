# 流式执行组合根：计划模型、内置算子、结果报告与执行器。

"""Streaming execution assembled from plan, operations, results and executor."""

from ...errors import StreamingExecutionError, StreamingPlanError
from .executor import StreamingExecutor
from .operations import (
    AddOperation,
    AffineOperation,
    StencilOperation,
    SumReducer,
)
from .plan import (
    AccessPlan,
    DependencyInput,
    HaloRegion,
    StreamingOperation,
    TileAccess,
)
from .results import (
    StreamingExecutionReport,
    StreamingReductionResult,
    StreamingResult,
)

__all__ = [
    "AccessPlan",
    "AddOperation",
    "AffineOperation",
    "DependencyInput",
    "HaloRegion",
    "StencilOperation",
    "StreamingExecutionError",
    "StreamingExecutionReport",
    "StreamingExecutor",
    "StreamingOperation",
    "StreamingPlanError",
    "StreamingReductionResult",
    "StreamingResult",
    "SumReducer",
    "TileAccess",
]
