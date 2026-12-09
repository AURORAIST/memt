"""Packed page-table validation and BF16 gather for the existing Flash reader."""

import torch
import triton
import triton.language as tl


def validate_page_inputs(block, hidden, read_pages, lengths, write_pages=None):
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
        raise ValueError("Page execution expects CUDA BF16 packed token rows")
    for table in (read_pages,) if write_pages is None else (read_pages, write_pages):
        if (
            table.shape != (len(lengths), block.num_heads)
            or table.device != hidden.device
            or table.dtype != torch.int64
            or not table.is_contiguous()
        ):
            raise ValueError(
                "Page execution requires contiguous address tables [samples, heads]"
            )


@triton.jit
def _gather_pages(pages, output, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    page = tl.program_id(1)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    address = tl.load(pages + page)
    value = tl.load(
        address.to(tl.pointer_type(tl.float32)) + offset,
        (offset < WIDTH) & (address != 0),
        other=0,
    )
    tl.store(output + page * WIDTH + offset, value, offset < WIDTH)


def gather_pages(pages, key_dim, value_dim, *, dtype=torch.bfloat16):
    output = torch.empty(
        (*pages.shape, key_dim, value_dim), device=pages.device, dtype=dtype
    )
    width = key_dim * value_dim
    _gather_pages[(triton.cdiv(width, 1024), pages.numel())](pages, output, width, 1024)
    return output
