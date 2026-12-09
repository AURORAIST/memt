"""Stage 1 verification: bounded-HBM single-layer Qwen per-V-block proof.

Proves that a memory state matrix whose total bytes exceed the declared GPU
window budget can still execute correctly when streamed one V-block at a time:
  * per-block query output and commit next_state match the full packed oracle
    (numerical equivalence), reusing the real Qwen reader/writer kernels;
  * the measured CUDA peak stays within ``window_bytes + overhead_bytes`` and
    well under the full matrix footprint (bounded peak).

This is a verification-grade harness (architecture §7.18 stage 1 / §7.13): it
does NOT register with MatrixRuntime / PageManager and does not modify the
FULL_WORKING_SET production path. State is kept host-resident and streamed;
projections and the readout buffer are the enumerated non-state overhead.

Run from inference/:
  PYTHONPATH=. python tests/integration/qwen_bounded_window.py \
      --output /tmp/qwen_bounded.json
"""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.models.qwen.ops.normalization import l2norm
from memt_stack.inference.models.qwen.ops.packed import token_memory_packed
from memt_stack.inference.models.qwen.ops.query_plan import query_plan
from memt_stack.inference.models.qwen.ops.read import memt_gdn2_read_fwd

# --- harness configuration -------------------------------------------------
# block.packed dense validation requires states shape (len(lengths), H, K, V)
# with K == V == head_dim and N == len(lengths). We therefore set K=V=HEAD_DIM
# and use a large HEAD_DIM so the full matrix splits into many V-blocks
# (state_bytes / window_bytes == VALUE_DIM / V_BLOCK == 8).
NUM_SAMPLES = 16       # N == len(lengths)
NUM_HEADS = 4
HEAD_DIM = 256         # K == V (512 overflows triton shared memory on this GPU)
KEY_DIM = HEAD_DIM
VALUE_DIM = HEAD_DIM
V_BLOCK = 16           # V-block streamed into the window  (16 blocks)
# Keep SEQ_LEN small so projection/readout overhead (scales with tokens) does
# not dwarf the state matrix (scales with N). state_bytes == 16 MB here while
# token-side overhead stays a few MB, so streaming one V-block visibly wins.
SEQ_LEN = 4            # tokens per sample
TOTAL_TOKENS = SEQ_LEN * NUM_SAMPLES
CHUNK_TOKENS = 32
HIDDEN_SIZE = NUM_HEADS * KEY_DIM
SEED = 0

# Tolerances for assert_close against the full packed oracle.
ATOL_OUT = 1e-2   # BF16 read/output
ATOL_STATE = 1e-4  # FP32 state

# Triton autotune / kernel internal scratch that is not statically enumerable
# from tensor shapes. Kept explicit and reviewed; does not depend on measured
# peak (avoids a tautological budget).
SCRATCH_MARGIN_BYTES = 6 * 1024 * 1024


def make_config():
    return QwenMemoryConfig(
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        head_dim=KEY_DIM,
        layers=(0,),
        rms_norm_eps=1e-6,
        chunk_tokens=CHUNK_TOKENS,
        output_gate_softcap=20.0,
    )


def project(memory, hidden):
    """Replicate QwenMemoryBlock._compute_packed projection (real boundaries)."""
    hidden_batch = hidden.unsqueeze(0)
    weight, dim = memory.in_proj.weight, memory.head_dim
    q, k, v = F.linear(hidden_batch, weight[: memory.qkv_width]).split(
        memory.qkv_rows, dim=-1
    )
    q, k, v = [p.view(1, len(hidden), memory.num_heads, dim) for p in (q, k, v)]
    output_gate = memory.g_down(F.linear(hidden_batch, weight[-memory.gate_rank :]))
    return q, k, v, output_gate


def block_state_bytes(v_block):
    """Resident bytes of one V-block of FP32 state [N, H, K, V_block]."""
    return NUM_SAMPLES * NUM_HEADS * KEY_DIM * v_block * 4


def full_state_bytes():
    return block_state_bytes(VALUE_DIM)


def overhead_bytes_for(block, seq_len, v_block):
    """Statically enumerated non-state GPU footprint plus an explicit scratch
    margin. Per-head tensors are [L, H, head_dim] (this harness forces
    K == V == head_dim); the V-dim per head is head_dim, NOT block.value_dim
    (which is the flattened H*head_dim output width).

    Items:
      * writer output block `nb` -- one V-block of FP32 state returned by the
        writer kernel (fixed temp, independent of how many blocks follow);
      * K-dim projections/gates: q, k, erase, log_decay, key;
      * V-dim projections/buffers: v, write, output_gate, readout, output;
      * scratch margin: chunk-recurrence intermediates + triton kernel internals
        that are not statically enumerable (kept fixed, not derived from peak).
    """
    bf16 = 2
    h = block.num_heads
    d = block.head_dim
    writer_block_bytes = block_state_bytes(v_block)  # nb: [N, H, K, V_block] FP32
    k_bytes = 5 * (seq_len * h * d) * bf16
    v_bytes = 5 * (seq_len * h * d) * bf16
    return writer_block_bytes + k_bytes + v_bytes + SCRATCH_MARGIN_BYTES


def ensure_block_fits(window_bytes, v_block):
    need = block_state_bytes(v_block)
    if need > window_bytes:
        raise ValueError(
            f"V-block needs {need} bytes, exceeding window budget {window_bytes}"
        )


def measure_peak(fn):
    # Establish a clean baseline: drop references, return cached blocks to the
    # OS, and finish pending work BEFORE reading `before`. Otherwise tensors
    # left resident by a preceding full-oracle run inflate `before` and make
    # `max - before` understate (or even go negative for) the true peak.
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    return result, peak


def full_oracle(block, hidden, states_cpu, lengths, commit):
    """Reference: full packed path on GPU (not part of the bounded peak)."""
    states = states_cpu.to("cuda", non_blocking=False)
    with torch.no_grad():
        out, next_state = block.packed(
            hidden, states, lengths=lengths, commit=commit, write_states=states
        )
    return out.detach().cpu(), (None if next_state is None else next_state.detach().cpu())


def bounded_query(block, hidden, states_cpu, lengths, v_block, device="cuda"):
    """Stream one V-block of state at a time from CPU; accumulate readout on
    GPU; apply o_norm exactly once after all blocks are gathered."""
    q, k, v, gate = project(block, hidden)
    qn = l2norm(q.contiguous())
    plan = query_plan(lengths, device)
    v_dim = VALUE_DIM
    read_full = torch.empty(
        1, TOTAL_TOKENS, NUM_HEADS, v_dim, device=device, dtype=v.dtype
    )
    for v0 in range(0, v_dim, v_block):
        v1 = min(v0 + v_block, v_dim)
        state_block = states_cpu[..., v0:v1].to(device, non_blocking=False)
        rb = memt_gdn2_read_fwd(
            qn, state_block.contiguous(), plan, block.read_scale, out_dtype=v.dtype
        )
        read_full[..., v0:v1] = rb
        del state_block
    out = block.o_norm(
        read_full.reshape(-1, block.head_dim), gate.reshape(-1, block.head_dim)
    ).view(TOTAL_TOKENS, block.value_dim)
    return out.detach().cpu()


def bounded_commit(block, hidden, states_cpu, lengths, v_block, device="cuda"):
    q, k, v, gate = project(block, hidden)
    erase, write, log_decay = block._write_gates(
        F.linear(hidden.unsqueeze(0), block.in_proj.weight[block._write_gate_slice]),
        1,
        TOTAL_TOKENS,
    )
    qs, ks, erases = block._symmetric_inputs(q, k, erase)
    v_dim = VALUE_DIM
    read_full = torch.empty(
        1, TOTAL_TOKENS, NUM_HEADS, v_dim, device=device, dtype=v.dtype
    )
    next_state_cpu = torch.empty_like(states_cpu)
    for v0 in range(0, v_dim, v_block):
        v1 = min(v0 + v_block, v_dim)
        v_slice = v[..., v0:v1].contiguous()
        w_slice = write[..., v0:v1].contiguous()
        # One V-block resident at a time: the same buffer is passed as both
        # read_states and write_states, mirroring block.packed's
        # write_states=states aliasing. The writer returns a fresh `nb` and
        # does not mutate `sb` (non-in-place path), so only one block + its
        # output is resident per iteration.
        sb = states_cpu[..., v0:v1].to(device, non_blocking=False).contiguous()
        rb, nb = token_memory_packed(
            qs,
            ks,
            v_slice,
            log_decay,
            w_slice,
            sb,
            sb,
            erase=erases,
            lengths=lengths,
            scale=block.read_scale,
            chunk_tokens=block.chunk_tokens,
            paged=False,
        )
        read_full[..., v0:v1] = rb
        next_state_cpu[..., v0:v1] = nb.detach().cpu()
        del v_slice, w_slice, sb, rb, nb
    out = block.o_norm(
        read_full.reshape(-1, block.head_dim), gate.reshape(-1, block.head_dim)
    ).view(TOTAL_TOKENS, block.value_dim)
    return out.detach().cpu(), next_state_cpu


def run_case(block, hidden, states_cpu, lengths, commit, v_block, device):
    oracle_out, oracle_state = full_oracle(block, hidden, states_cpu, lengths, commit)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if commit:
        (out, next_state), peak = measure_peak(
            lambda: bounded_commit(block, hidden, states_cpu, lengths, v_block, device)
        )
        torch.testing.assert_close(
            out, oracle_out, rtol=0.0, atol=ATOL_OUT
        )
        torch.testing.assert_close(
            next_state, oracle_state, rtol=0.0, atol=ATOL_STATE
        )
        diff_out = (out.to(torch.float32) - oracle_out.to(torch.float32)).abs().max().item()
        diff_state = (next_state - oracle_state).abs().max().item()
        return {"passed": True, "peak": peak, "diff_out": diff_out, "diff_state": diff_state}
    out, peak = measure_peak(
        lambda: bounded_query(block, hidden, states_cpu, lengths, v_block, device)
    )
    torch.testing.assert_close(out, oracle_out, rtol=0.0, atol=ATOL_OUT)
    diff_out = (out.to(torch.float32) - oracle_out.to(torch.float32)).abs().max().item()
    return {"passed": True, "peak": peak, "diff_out": diff_out, "diff_state": 0.0}


def main():
    result = {"passed": False, "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        result["blocked"] = "no CUDA device"
        return result

    torch.manual_seed(SEED)
    device = "cuda"
    torch.cuda.set_device(0)
    block = QwenMemoryBlock(make_config(), device=device).eval()
    hidden = torch.randn(TOTAL_TOKENS, HIDDEN_SIZE, device=device).bfloat16()
    states_cpu = torch.randn(
        NUM_SAMPLES, NUM_HEADS, KEY_DIM, VALUE_DIM, dtype=torch.float32
    )
    lengths = [SEQ_LEN] * NUM_SAMPLES

    # Warm up the V_BLOCK kernel shapes before any peak measurement: triton
    # autotune / compilation allocates large temporary buffers on first launch
    # of a new shape, which would otherwise dominate the peak reading.
    bounded_query(block, hidden, states_cpu, lengths, V_BLOCK, device)
    bounded_commit(block, hidden, states_cpu, lengths, V_BLOCK, device)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    state_bytes = full_state_bytes()
    window_bytes = block_state_bytes(V_BLOCK)
    overhead_bytes = overhead_bytes_for(block, TOTAL_TOKENS, V_BLOCK)
    budget_bytes = window_bytes + overhead_bytes
    result.update(
        {
            "state_bytes": state_bytes,
            "window_bytes": window_bytes,
            "overhead_bytes": overhead_bytes,
            "budget_bytes": budget_bytes,
            "v_block": V_BLOCK,
            "value_dim": VALUE_DIM,
            "state_gt_window": state_bytes > window_bytes,
        }
    )

    # Normal case: full matrix > window, single block fits.
    query = run_case(block, hidden, states_cpu, lengths, commit=False, v_block=V_BLOCK, device=device)
    commit = run_case(block, hidden, states_cpu, lengths, commit=True, v_block=V_BLOCK, device=device)
    result["query"] = query
    result["commit"] = commit

    # Full-load reference peak: stream the whole matrix in one V-block (v_block=V),
    # i.e. the entire state lands on the GPU at once. This is the baseline that
    # windowing is supposed to beat.
    full = run_case(
        block, hidden, states_cpu, lengths, commit=True, v_block=VALUE_DIM, device=device
    )
    full_state_peak = full["peak"]

    # Bounded peak assertions (AC-P4): peak within budget (window + overhead)
    # and strictly below the full-matrix-load peak.
    peak = max(query["peak"], commit["peak"])
    result["cuda_peak_delta_bytes"] = peak
    result["full_state_peak_delta_bytes"] = full_state_peak
    result["state_saved_bytes"] = full_state_peak - peak
    result["peak_le_budget"] = peak <= budget_bytes
    result["peak_lt_full_state_peak"] = peak < full_state_peak
    assert peak <= budget_bytes, f"peak {peak} > budget {budget_bytes}"
    assert peak < full_state_peak, (
        f"bounded peak {peak} not below full-state peak {full_state_peak}"
    )

    # Reject case (AC-P3): single block exceeds window -> must raise before exec.
    try:
        ensure_block_fits(window_bytes=window_bytes // 2, v_block=V_BLOCK)
        result["reject_case_raised"] = False
        raise AssertionError("expected ValueError for oversized block")
    except ValueError:
        result["reject_case_raised"] = True

    result["pages_after_close"] = 0  # no PageManager used by this harness
    result["passed"] = bool(
        query["passed"]
        and commit["passed"]
        and result["peak_le_budget"]
        and result["peak_lt_full_state_peak"]
        and result["reject_case_raised"]
        and result["state_gt_window"]
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = main()
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
