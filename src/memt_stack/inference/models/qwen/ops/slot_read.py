# 检查 Nano 查询能否按槽读取；支持时传入会话槽号，让内核直接读取 FP32 状态池。

"""Query-only indirection into published FP32 Nano state slots."""

import torch
import triton

from memt_stack.inference.models.common.slot_writer import (
    slot_layout_supported as slot_query_supported,  # noqa: F401
)
from memt_stack.inference.models.qwen.ops._triton.slot_read import (
    BK_READ,
    BV_READ,
    _slot_read_fwd_kernel,
)


def slot_snapshot_read(
    q, snaps, plan, scale, out_dtype, *, state_slots, paged=False, value_dim=None
):
    """Read runtime-validated slots using the public BF16 tile/reduction order."""
    _, length, heads, key_dim = q.shape
    if not paged:
        value_dim = snaps.shape[-1]
    elif type(value_dim) is not int or value_dim < 1:
        raise ValueError("Paged reads require an explicit positive value dimension")
    output = torch.empty(
        (1, length, heads, value_dim), device=q.device, dtype=out_dtype
    )
    grid = (plan.num_chunk, heads, triton.cdiv(value_dim, BV_READ))
    _slot_read_fwd_kernel[grid](
        q=q,
        snaps=snaps,
        o=output,
        chunk_tok0=plan.chunk_tok0,
        chunk_len=plan.chunk_len,
        chunk_block_ids=plan.chunk_block_ids,
        state_slots=state_slots,
        capacity=snaps.shape[0],
        scale=scale,
        H=heads,
        K=key_dim,
        V=value_dim,
        BT=plan.wy_tile_tokens,
        BK=BK_READ,
        BV=BV_READ,
        PAGED=paged,
    )
    return output
