# 批量（VABP）规划与执行：任务模型、足迹、就绪规划、tile scratch 与完成预留。

from .completion import (
    CompletionReservation,
    ProtectedExecutionReport,
    ProtectedWindow,
    stage_protected_update,
)
from .executor import (
    BatchExecutionError,
    BatchExecutionResult,
    PageTaskResult,
    VABPExecutor,
    execute_batch,
)
from .footprint import (
    BatchBindings,
    ObjectReadFootprint,
    PageVersionFootprint,
    TaskFootprint,
    VersionAwareCostModel,
)
from .task import BatchSpec, PageTaskOperation, TaskSpec
from .tile_scratch import TileScratch, TileScratchAdmission, preflight_tile_scratch
from .vabp import PlanReport, VABPPlanner, choose_ready

__all__ = [
    "BatchBindings",
    "BatchExecutionError",
    "BatchExecutionResult",
    "BatchSpec",
    "CompletionReservation",
    "ObjectReadFootprint",
    "PageTaskOperation",
    "PageTaskResult",
    "PageVersionFootprint",
    "PlanReport",
    "ProtectedExecutionReport",
    "ProtectedWindow",
    "TaskFootprint",
    "TaskSpec",
    "TileScratch",
    "TileScratchAdmission",
    "VABPExecutor",
    "VABPPlanner",
    "VersionAwareCostModel",
    "choose_ready",
    "execute_batch",
    "preflight_tile_scratch",
    "stage_protected_update",
]
