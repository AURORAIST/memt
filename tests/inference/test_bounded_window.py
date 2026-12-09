"""Unit tests for the stage-1 bounded-window V-block streaming proof.

These run on CPU (no GPU required) and verify the *algorithmic core* of the
integration harness in ``tests/integration/qwen_bounded_window.py``:

  * slicing the state matrix along V and calling the real reference reader /
    writer per block reproduces the full packed path numerically (AC-P1/P2),
  * an oversized V-block is rejected before execution (AC-P3),
  * ``o_norm`` is applied exactly once after all V-blocks are gathered, never
    per block (AC-P5).

The integration harness exercises the same slicing loop against the real CUDA
kernels; these tests guard the slicing logic and structural invariants on the
CPU reference path so they keep passing without a GPU.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.models.qwen.ops.reference import (
    commit_scan as reference_commit_scan,
)
from memt_stack.inference.models.qwen.ops.reference import (
    reference_l2norm,
    snapshot_read,
)


# -- tiny CPU block ---------------------------------------------------------
def _make_block():
    cfg = QwenMemoryConfig(
        hidden_size=16,
        num_heads=2,
        head_dim=8,  # K == V (packed validation requires states [N,H,K,V])
        layers=(0,),
        rms_norm_eps=1e-6,
        chunk_tokens=16,
        output_gate_softcap=20.0,
    )
    return QwenMemoryBlock(cfg, device="cpu")


def _project(block, hidden):
    """Mirror QwenMemoryBlock._reference_packed projection exactly."""
    hidden_batch = hidden.unsqueeze(0)
    weight, dim = block.in_proj.weight, block.head_dim
    q, k, v = F.linear(hidden_batch, weight[: block.qkv_width]).split(
        block.qkv_rows, dim=-1
    )
    q, k, v = [p.view(1, len(hidden), block.num_heads, dim) for p in (q, k, v)]
    output_gate = block.g_down(F.linear(hidden_batch, weight[-block.gate_rank :]))
    return q, k, v, output_gate


# -- bounded CPU streaming (same loop structure as the GPU harness) ---------
def bounded_query_ref(block, hidden, states, lengths, v_block):
    q, _k, _v, output_gate = _project(block, hidden)
    qn = reference_l2norm(q).squeeze(0)  # [L, H, K]
    v_dim = states.shape[-1]
    read_full = torch.empty(hidden.shape[0], block.num_heads, v_dim, dtype=states.dtype)
    for v0 in range(0, v_dim, v_block):
        v1 = min(v0 + v_block, v_dim)
        read_full[..., v0:v1] = snapshot_read(
            qn, states[..., v0:v1], lengths, block.read_scale
        )
    return block._reference_output(read_full, output_gate)


def bounded_commit_ref(block, hidden, states, lengths, v_block):
    q, k, v, output_gate = _project(block, hidden)
    erase, write, log_decay = block._write_gates(
        F.linear(hidden.unsqueeze(0), block.in_proj.weight[block._write_gate_slice]),
        1,
        len(hidden),
    )
    qn = reference_l2norm(q).squeeze(0)  # [L, H, K]
    key = (reference_l2norm(k).float() * erase.float()).to(k.dtype).squeeze(0)
    v_dim = states.shape[-1]
    read_full = torch.empty(hidden.shape[0], block.num_heads, v_dim, dtype=states.dtype)
    next_state = torch.empty_like(states)
    for v0 in range(0, v_dim, v_block):
        v1 = min(v0 + v_block, v_dim)
        rb, nb = reference_commit_scan(
            qn,
            key,
            v[..., v0:v1].squeeze(0),
            write[..., v0:v1].squeeze(0),
            log_decay.squeeze(0),
            states[..., v0:v1],
            lengths,
            scale=block.read_scale,
            chunk_tokens=block.chunk_tokens,
        )
        read_full[..., v0:v1] = rb
        next_state[..., v0:v1] = nb
    out = block._reference_output(read_full, output_gate)
    return out, next_state


# -- fixtures ---------------------------------------------------------------
def _case():
    torch.manual_seed(0)
    block = _make_block()
    lengths = [2, 2]  # N == 2 samples, 4 tokens total
    n = len(lengths)
    # Reference packed path requires states [N, H, head_dim, head_dim] (K == V).
    states = torch.randn(n, block.num_heads, block.head_dim, block.head_dim, dtype=torch.float32)
    hidden = torch.randn(sum(lengths), block.hidden_size, dtype=torch.bfloat16)
    return block, hidden, states, lengths


# -- tests ------------------------------------------------------------------
def test_bounded_query_equivalent_to_full_oracle():
    block, hidden, states, lengths = _case()
    oracle_out, _ = block.packed(hidden, states, lengths=lengths, commit=False, write_states=states)
    bounded_out = bounded_query_ref(block, hidden, states, lengths, v_block=2)
    torch.testing.assert_close(oracle_out, bounded_out, atol=1e-5, rtol=0.0)


def test_bounded_commit_equivalent_to_full_oracle():
    block, hidden, states, lengths = _case()
    _o, oracle_state = block.packed(hidden, states, lengths=lengths, commit=True, write_states=states)
    _out, bounded_state = bounded_commit_ref(block, hidden, states, lengths, v_block=2)
    torch.testing.assert_close(oracle_state, bounded_state, atol=1e-5, rtol=0.0)


def test_block_splits_into_multiple_v_blocks():
    """Sanity: the case actually exercises >1 V-block (otherwise the proof is trivial)."""
    _block, _hidden, states, _lengths = _case()
    v_block = 2
    n_blocks = (states.shape[-1] + v_block - 1) // v_block
    assert n_blocks >= 2, f"need multiple V-blocks, got {n_blocks}"


def test_ensure_block_fits_rejects_oversized_block():
    # Imported lazily so CPU-only collection is not forced to resolve the
    # CUDA-only triton symbols pulled in by the integration harness module.
    from tests.inference.integration.qwen_bounded_window import (
        V_BLOCK,
        block_state_bytes,
        ensure_block_fits,
    )

    # A window smaller than one V-block must be rejected before execution.
    with pytest.raises(ValueError):
        ensure_block_fits(window_bytes=block_state_bytes(V_BLOCK) // 2, v_block=V_BLOCK)

    # An exactly-fitting (or larger) window must be accepted.
    ensure_block_fits(window_bytes=block_state_bytes(V_BLOCK), v_block=V_BLOCK)


def test_onorm_applied_once_after_gathering():
    block, hidden, states, lengths = _case()

    calls = {"n": 0}
    orig_forward = block.o_norm.forward

    def counting_forward(*args, **kwargs):
        calls["n"] += 1
        return orig_forward(*args, **kwargs)

    block.o_norm.forward = counting_forward
    try:
        # Full oracle: exactly one o_norm (baseline).
        calls["n"] = 0
        block.packed(hidden, states, lengths=lengths, commit=False, write_states=states)
        assert calls["n"] == 1, f"oracle o_norm calls {calls['n']}"

        # Bounded streaming: exactly one o_norm after all blocks gathered.
        calls["n"] = 0
        bounded_query_ref(block, hidden, states, lengths, v_block=2)
        assert calls["n"] == 1, f"bounded o_norm calls {calls['n']}"
    finally:
        block.o_norm.forward = orig_forward
