# 沿各会话的写入块扫描 WY 变换，在 FP32 中递推记忆矩阵并输出最终状态。

"""Scan WY write tiles into FP32 memory snapshots and final states."""

import torch
import triton

from memt_stack.inference.models.common.state_scan import _fwd_h_kernel
from memt_stack.inference.models.deepseek.ops.layout import ChunkPlan


def _grid_and_blocks(plan: ChunkPlan, H: int, K: int, V: int, dtype):
    key_block_size = max(16, triton.next_power_of_2(K))
    value_block_size = 16 if K > 256 and dtype != torch.bfloat16 else 32
    stages = 3 if K == 256 and H <= 16 and dtype == torch.bfloat16 else 1

    def grid(meta):
        return (triton.cdiv(V, value_block_size) * plan.num_sample * H,)

    return grid, key_block_size, value_block_size, stages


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
    _, _length, num_heads, key_dim = kg.shape
    value_dim = u_wy.shape[-1]
    grid, key_block_size, value_block_size, stages = _grid_and_blocks(
        plan, num_heads, key_dim, value_dim, kg.dtype
    )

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

    _fwd_h_kernel[grid](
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
        BV=value_block_size,
        num_warps=8 if key_dim > 256 else 4,
        num_stages=stages,
        USE_H0=initial_state is not None,
        STORE_HT=output_final_state,
    )
    return snaps, final_state
