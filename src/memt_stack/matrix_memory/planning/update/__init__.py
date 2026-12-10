# 动态矩阵更新：编译、准入、两槽流水线、执行、调度与运行时入口。

from .update_admission import UpdateAdmission
from .update_compiler import (
    BoundUpdatePlan,
    PageTransition,
    UpdatePlan,
    UpdateSpec,
    compile_snapshot_update,
    compile_update,
)
from .update_executor import stage_update
from .update_pipeline import stage_update_pipeline
from .update_runtime import (
    UpdateResult,
    execute_update,
    stage_bound_pages,
)
from .update_scheduler import (
    iter_evolution_candidates,
    iter_update_candidates,
    iter_vabp_candidates,
)

__all__ = [
    "BoundUpdatePlan",
    "PageTransition",
    "UpdateAdmission",
    "UpdatePlan",
    "UpdateResult",
    "UpdateSpec",
    "compile_snapshot_update",
    "compile_update",
    "execute_update",
    "iter_evolution_candidates",
    "iter_update_candidates",
    "iter_vabp_candidates",
    "stage_bound_pages",
    "stage_update",
    "stage_update_pipeline",
]
