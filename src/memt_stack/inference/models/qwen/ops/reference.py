# 用纯 PyTorch 复算 Stable GDN-2 的读出与 WY 写入，使无 CUDA 的环境也能真实执行记忆层。

"""Device-agnostic FP64 reference for the Qwen/Nemotron memory block.

The serving path is Triton-only. This module repeats the same algebra with plain
tensor operations so a CPU state pool can run a real query and commit. Every
intermediate is FP64 because the reference exists to be obviously correct rather
than fast; only the final state is rounded to the FP32 pool dtype.

Conventions match ``memt_stack.inference.models.qwen.ops.packed``:

* ``g`` is the within-chunk cumulative decay in log2 units, restarted at every
  write chunk;
* the erase gate is already folded into ``key`` (``b`` is the identity);
* a chunk forms ``T[i, j] = <k_i, k_j> 2^(g_i - g_j)`` for ``j < i`` and uses
  ``A = (I + T)^-1`` for the WY write/value transforms;
* the read of a token is taken from its sample-start snapshot, so a commit's
  residual comes from the published state while its final state advances.
"""

import math

import torch

LN2 = math.log(2.0)


def reference_l2norm(inputs):
    """FLA's L2 kernel: y = x / sqrt(sum(x^2) + eps), rounded to the input dtype."""
    values = inputs.to(torch.float32)
    rstd = torch.rsqrt(values.pow(2).sum(-1, keepdim=True) + 1e-6)
    return (values * rstd).to(inputs.dtype)


def _offsets(lengths):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return offsets


def validate_reference_inputs(block, hidden_states, states, lengths):
    """Reject geometry the reference cannot answer instead of failing in a kernel."""
    if hidden_states.ndim != 2 or hidden_states.shape[1] != block.hidden_size:
        raise ValueError("Memory expects [tokens, hidden_size] hidden states")
    if hidden_states.device.type == "cuda":
        raise ValueError("The reference memory path expects CPU hidden states")
    if hidden_states.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("The reference memory path expects FP32 or BF16 hidden states")
    if (
        not lengths
        or any(type(length) is not int or length < 1 for length in lengths)
        or sum(lengths) != len(hidden_states)
    ):
        raise ValueError("Packed sample lengths must cover the hidden token rows")
    expected = (len(lengths), block.num_heads, block.head_dim, block.head_dim)
    if (
        tuple(states.shape) != expected
        or states.dtype != torch.float32
        or states.device != hidden_states.device
    ):
        raise ValueError(f"Memory expects FP32 states {expected} on the hidden device")


def snapshot_read(query, states, lengths, scale):
    """``read[t] = scale * q_t @ S_sample(t)`` for ``states`` shaped [N, H, K, V]."""
    if query.ndim != 3 or states.ndim != 4 or query.shape[1:] != states.shape[1:3]:
        raise ValueError("Reference read expects [T, H, K] queries and [N, H, K, V]")
    if sum(lengths) != len(query):
        raise ValueError("Packed sample lengths must cover the query rows")
    output = torch.empty(
        len(query),
        states.shape[1],
        states.shape[3],
        dtype=torch.float32,
        device=query.device,
    )
    offsets = _offsets(lengths)
    for index, length in enumerate(lengths):
        rows = slice(offsets[index], offsets[index + 1])
        output[rows] = (
            torch.einsum(
                "thk,hkv->thv",
                query[rows].to(torch.float64),
                states[index].to(torch.float64),
            )
            * scale
        ).to(torch.float32)
    return output


def commit_scan(
    query, key, value, write, log_decay, states, lengths, *, scale, chunk_tokens
):
    """Return the commit residual and the advanced states.

    ``states`` is read as the published snapshot for the residual and as the
    recurrence seed for the final state, mirroring the serving kernels.
    """
    read = snapshot_read(query, states, lengths, scale)
    final = torch.empty_like(states)
    offsets = _offsets(lengths)
    for index, length in enumerate(lengths):
        state = states[index].to(torch.float64)
        start = offsets[index]
        for base in range(0, length, chunk_tokens):
            stop = min(base + chunk_tokens, length)
            rows = slice(start + base, start + stop)
            decay = torch.cumsum(log_decay[rows].to(torch.float64) / LN2, dim=0)
            key_chunk = key[rows].to(torch.float64).permute(1, 0, 2)
            value_chunk = value[rows].to(torch.float64).permute(1, 0, 2)
            write_chunk = write[rows].to(torch.float64).permute(1, 0, 2)
            decay_chunk = decay.permute(1, 0, 2)
            last = decay_chunk[:, -1]
            tokens = stop - base
            lower = torch.tril(
                torch.ones(tokens, tokens, dtype=torch.bool, device=state.device),
                diagonal=-1,
            )
            # T[i, j] = sum_c k_i,c k_j,c 2^(g_i,c - g_j,c), strictly lower.
            gated = torch.exp2(decay_chunk[:, :, None, :] - decay_chunk[:, None, :, :])
            scores = (gated * key_chunk[:, :, None, :] * key_chunk[:, None, :, :]).sum(
                -1
            )
            matrix = torch.eye(tokens, dtype=torch.float64, device=state.device)
            matrix = matrix + scores * lower
            value_transform = torch.linalg.solve_triangular(
                matrix, value_chunk * write_chunk, upper=False, unitriangular=True
            )
            write_transform = torch.linalg.solve_triangular(
                matrix,
                key_chunk * torch.exp2(decay_chunk),
                upper=False,
                unitriangular=True,
            )
            update = value_transform - torch.bmm(write_transform, state)
            scaled_key = key_chunk * torch.exp2(last[:, None, :] - decay_chunk)
            state = state * torch.exp2(last)[:, :, None] + torch.bmm(
                scaled_key.transpose(1, 2), update
            )
        final[index] = state.to(torch.float32)
    return read, final
