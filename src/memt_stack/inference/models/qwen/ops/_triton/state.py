# 沿写入块递推 Stable GDN-2 的 FP32 状态，并按计划产出中间快照与最终状态。

"""Scan WY write tiles into FP32 memory snapshots and final states."""

import torch
import triton

from memt_stack.inference.models.common.state_scan import _fwd_h_kernel, _fwd_h_wy_kernel
from memt_stack.inference.models.qwen.ops.layout import ChunkPlan

__all__ = ["memt_gdn2_fwd_h", "memt_gdn2_fwd_h_wy"]


def _configs():
    """Autotuning configurations for the FP32 state scan."""
    import os

    from memt_stack.inference._vendor.fla.utils import IS_NVIDIA_BLACKWELL

    if os.environ.get("MEMT_NO_AUTOTUNE") == "1":
        return [triton.Config({"BV": 32}, num_warps=2, num_stages=2)]
    warps = [2] if IS_NVIDIA_BLACKWELL else [2, 4]
    return [
        triton.Config(
            {"BV": value_block_size}, num_warps=num_warps, num_stages=num_stages
        )
        for value_block_size in [32, 64]
        for num_warps in warps
        for num_stages in [2, 3]
    ]


_dense_scan = triton.autotune(configs=_configs(), key=["H", "K", "V", "BT"])(
    _fwd_h_kernel
)
_wy_scan = triton.autotune(configs=_configs(), key=["H", "K", "V", "BT"])(
    _fwd_h_wy_kernel
)


def _grid_and_blocks(plan: ChunkPlan, H: int, K: int, V: int):
    key_block_size = max(16, triton.next_power_of_2(K))

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]) * plan.num_sample * H,)

    return grid, key_block_size


def memt_gdn2_fwd_h(
    kg: torch.Tensor,
    w_wy: torch.Tensor,
    u_wy: torch.Tensor,
    gk: torch.Tensor,
    plan: ChunkPlan,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    state_slots: torch.Tensor | None = None,
    write_slots: torch.Tensor | None = None,
    paged: bool = False,
):
    """Scan token updates and return snapshots and candidate states.

    ``state_slots`` selects the readable source rows. In-place writers may store
    into different ``write_slots`` so a commit never overwrites its source.
    """
    _, _L, num_heads, key_dim = kg.shape
    value_dim = u_wy.shape[-1]
    grid, key_block_size = _grid_and_blocks(plan, num_heads, key_dim, value_dim)

    in_place = state_slots is not None
    if write_slots is not None and (
        not in_place or len(write_slots) != len(state_slots)
    ):
        raise ValueError("Destination slots require matching source slots")
    snaps = (
        None
        if in_place
        else kg.new_zeros(
            plan.num_block, num_heads, key_dim, value_dim, dtype=torch.float32
        )
    )
    final_state = (
        kg.new_zeros(
            plan.num_sample, num_heads, key_dim, value_dim, dtype=torch.float32
        )
        if output_final_state and not in_place
        else None
    )

    # Autotuning would execute the same in-place update repeatedly.
    kernel = _fwd_h_kernel if in_place else _dense_scan
    launch = dict(BV=32, num_warps=2, num_stages=2) if in_place else {}
    kernel[grid](
        kg=kg,
        w_wy=w_wy,
        u_wy=u_wy,
        gk=gk,
        snaps=snaps,
        h0=initial_state,
        ht=initial_state if in_place else final_state,
        state_slots=state_slots,
        write_slots=write_slots if in_place else None,
        SLOT_CAPACITY=initial_state.shape[0] if in_place else 0,
        SPLIT_SLOTS=write_slots is not None,
        PAGED=paged,
        sample_chunk_offsets=plan.sample_chunk_offsets,
        chunk_tok0=plan.chunk_tok0,
        chunk_len=plan.chunk_len,
        chunk_block_ids=plan.chunk_block_ids,
        chunk_is_block_start=plan.chunk_is_block_start,
        chunk_commits=plan.chunk_commits,
        H=num_heads,
        K=key_dim,
        V=value_dim,
        BT=plan.wy_tile_tokens,
        BK=key_block_size,
        USE_H0=initial_state is not None,
        STORE_HT=output_final_state,
        **launch,
    )
    return snaps, final_state


def memt_gdn2_fwd_h_wy(
    key: torch.Tensor,
    value: torch.Tensor,
    w_gate: torch.Tensor,
    gk: torch.Tensor,
    akk: torch.Tensor,
    plan: ChunkPlan,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    state_slots: torch.Tensor | None = None,
    write_slots: torch.Tensor | None = None,
    paged: bool = False,
):
    """Fused WY-U scan: form the write/value tiles inside the state recurrence.

    ``akk`` is the solved within-chunk inverse from ``chunk_gdn2_fwd_intra``. The
    caller passes the erase-gated ``key`` and the write gate, never ``w`` or ``u``.
    """
    _, _L, num_heads, key_dim = key.shape
    value_dim = value.shape[-1]
    grid, key_block_size = _grid_and_blocks(plan, num_heads, key_dim, value_dim)

    in_place = state_slots is not None
    if write_slots is not None and (
        not in_place or len(write_slots) != len(state_slots)
    ):
        raise ValueError("Destination slots require matching source slots")
    snaps = (
        None
        if in_place
        else key.new_zeros(
            plan.num_block, num_heads, key_dim, value_dim, dtype=torch.float32
        )
    )
    final_state = (
        key.new_zeros(
            plan.num_sample, num_heads, key_dim, value_dim, dtype=torch.float32
        )
        if output_final_state and not in_place
        else None
    )
    # Autotuning would execute the same in-place update repeatedly.
    kernel = _fwd_h_wy_kernel if in_place else _wy_scan
    launch = dict(BV=32, num_warps=2, num_stages=2) if in_place else {}
    kernel[grid](
        key=key,
        value=value,
        w_gate=w_gate,
        gk=gk,
        akk=akk,
        snaps=snaps,
        h0=initial_state,
        ht=initial_state if in_place else final_state,
        state_slots=state_slots,
        write_slots=write_slots if in_place else None,
        SLOT_CAPACITY=initial_state.shape[0] if in_place else 0,
        SPLIT_SLOTS=write_slots is not None,
        PAGED=paged,
        sample_chunk_offsets=plan.sample_chunk_offsets,
        chunk_tok0=plan.chunk_tok0,
        chunk_len=plan.chunk_len,
        chunk_block_ids=plan.chunk_block_ids,
        chunk_is_block_start=plan.chunk_is_block_start,
        chunk_commits=plan.chunk_commits,
        H=num_heads,
        K=key_dim,
        V=value_dim,
        BT=plan.wy_tile_tokens,
        BK=key_block_size,
        USE_H0=initial_state is not None,
        STORE_HT=output_final_state,
        **launch,
    )
    return snaps, final_state
