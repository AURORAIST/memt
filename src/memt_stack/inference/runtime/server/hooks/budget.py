# 计算 MemT 显存池预算，并在原生 KV cache 之间保留剩余空间。

"""SGLang eager allocation budget."""

from dataclasses import dataclass

from memt_stack.inference.runtime.config import RuntimeConfig
from memt_stack.inference.runtime.residency.config import gpu_slot_capacity

_GIB = 1 << 30


@dataclass(frozen=True)
class PoolBudget:
    pool_bytes: int
    remaining_bytes: int
    max_sessions: int


def calculate_budget(
    *,
    free_gib: float,
    pre_model_load_gib: float,
    mem_fraction_static: float,
    session_bytes: int,
    config: RuntimeConfig,
) -> PoolBudget:
    """Apply SGLang's eager budget; the session bound does not guarantee min KV."""
    # mem_cache/kv_cache_configurator.py:1527-1548,1570: inputs are GiB.
    # The eager path has no post-capture reserve. Qwen's native Mamba budget is
    # subsequently handled by SGLang (1549-1550), hence the post-KV token check.
    available_bytes = int(
        (free_gib - pre_model_load_gib * (1 - mem_fraction_static)) * _GIB
    )
    from memt_stack.inference.runtime.features import candidate_slots_per_transaction

    private_slots = (
        config.max_inflight_commits_per_rank * candidate_slots_per_transaction()
    )
    pool_bytes = (
        gpu_slot_capacity(config) + config.max_inflight_commits_per_rank
    ) * session_bytes
    if config.matrix_hbm_bytes:
        pool_bytes = config.matrix_hbm_bytes
    if config.coordinated_native:
        pool_bytes = config.coordinated_hbm_bytes
    # Leave at least one byte for KV; equality is insufficient. This is an upper
    # bound before native GDN reservation, allocator rounding and min_kv_tokens.
    max_sessions = max(
        0,
        (available_bytes - 1) // session_bytes
        - private_slots
        - config.max_inflight_commits_per_rank,
    )
    return PoolBudget(pool_bytes, available_bytes - pool_bytes, max_sessions)
