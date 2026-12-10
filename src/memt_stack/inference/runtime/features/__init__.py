# 读取性能与数值相关的实验开关，检查 CUDA Graph、直接按槽读取等功能的组合与依赖。

"""Opt-in graph and slot readers; metadata caching is enabled by default."""

from memt_stack.inference.runtime.features.flags import (
    candidate_slots_per_transaction,
    commit_chunk_policy,
    enabled,
    native_flag,
    overlap_phases,
)
from memt_stack.inference.runtime.features.graph import (
    execution_identity,
    require_flash_capture_owners,
    sync_graph_config,
    validate_flash_decode_graph,
    validate_graphs,
    validate_native_kv_capacity,
    validate_overlap,
    validate_query_chunks,
)
from memt_stack.inference.runtime.features.numerics import (
    NUMERICS_TIERS,
    STRICT_NUMERICS_SWITCHES,
    numerics_tier,
    strict_numerics_pending,
    validate_numerics_tier,
)

__all__ = [
    "NUMERICS_TIERS",
    "STRICT_NUMERICS_SWITCHES",
    "candidate_slots_per_transaction",
    "commit_chunk_policy",
    "enabled",
    "execution_identity",
    "native_flag",
    "numerics_tier",
    "overlap_phases",
    "require_flash_capture_owners",
    "strict_numerics_pending",
    "sync_graph_config",
    "validate_flash_decode_graph",
    "validate_graphs",
    "validate_native_kv_capacity",
    "validate_numerics_tier",
    "validate_overlap",
    "validate_query_chunks",
]
