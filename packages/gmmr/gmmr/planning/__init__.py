"""Experimental batch planning layer. Not part of the Stable public API."""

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
from .tile_scratch import TileScratch, TileScratchAdmission
from .live_tasks import LiveTaskChoice, LiveTaskReport, TaskWindowBlocked
from .task import BatchSpec, PageTaskOperation, TaskSpec
from .vabp import PlanReport, VABPPlanner

__all__ = [
    "BatchBindings",
    "BatchExecutionError",
    "BatchExecutionResult",
    "BatchSpec",
    "LiveTaskChoice",
    "LiveTaskReport",
    "ObjectReadFootprint",
    "PageVersionFootprint",
    "PageTaskOperation",
    "PageTaskResult",
    "PlanReport",
    "TaskFootprint",
    "TaskSpec",
    "TaskWindowBlocked",
    "TileScratch",
    "TileScratchAdmission",
    "VABPExecutor",
    "VABPPlanner",
    "VersionAwareCostModel",
    "execute_batch",
]
