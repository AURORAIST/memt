"""Validate packed runtime slot geometry without synchronizing GPU metadata."""

import torch


def slot_layout_supported(block, hidden, state_pool, slots, lengths):
    if (
        hidden.ndim != 2
        or hidden.shape[1] != block.hidden_size
        or not hidden.is_cuda
        or hidden.dtype != torch.bfloat16
        or not lengths
        or any(type(n) is not int or n < 1 for n in lengths)
        or sum(lengths) != len(hidden)
        or sum(lengths) >= 2**31
    ):
        return False
    if (
        state_pool.ndim != 4
        or state_pool.shape[0] < 1
        or tuple(state_pool.shape[1:])
        != (block.num_heads, block.head_dim, block.head_dim)
        or state_pool.dtype != torch.float32
        or not state_pool.is_contiguous()
        or state_pool.device != hidden.device
        or slots.ndim != 1
        or slots.numel() != len(lengths)
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
        or slots.device != hidden.device
    ):
        return False

    return True


def validate_slot_writer(block, hidden, state_pool, slots, lengths):
    if not slot_layout_supported(block, hidden, state_pool, slots, lengths):
        raise ValueError("Invalid candidate pool, hidden rows or writer slot geometry")
