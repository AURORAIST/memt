"""GPU integration: TILED head-subset streaming is numerically equivalent to the
FULL_WORKING_SET oracle, keeps the pinned-window peak within ``window_bytes``,
and leaks no pages. Reuses the real QwenMemoryBlock triton kernels.

Run: PYTHONPATH=. python tests/integration/memt_tiled_window.py --output /tmp/t.json
"""
import argparse
import gc
import json

import torch

from memt_stack.inference.models.common.matrix_adapter import MemTMatrixAdapter, NativeRequest
from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.state.geometry import StateGeometry

H, DIM, L = 4, 8, 4
HIDDEN = H * DIM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")

    torch.manual_seed(0)
    cfg = QwenMemoryConfig(
        hidden_size=HIDDEN, num_heads=H, head_dim=DIM, layers=(0,),
        rms_norm_eps=1e-6, chunk_tokens=16, output_gate_softcap=20.0,
    )
    block = QwenMemoryBlock(cfg, device=dev)
    pool = type("P", (), {"geometry": StateGeometry({0: (1, H, DIM, DIM)})})()
    per_head = DIM * DIM * 4
    # window < full working set (H*per_head): query -> 2 heads/stage (2 stages),
    # commit -> 1 head/stage (4 stages), so both paths exercise multiple windows.
    window_bytes = per_head * 2
    adapter = MemTMatrixAdapter(pool, 0, block, tiled_window_bytes=window_bytes)
    assert adapter._tiled_enabled

    torch.manual_seed(1)
    states = {mid: torch.randn(DIM, DIM, dtype=torch.float32, device=dev)
              for mid in adapter._head_ids}
    pages = PageManager({(DIM, DIM): 64}, max_bytes=10**9, scratch_bytes=10**7, device=dev)
    runtime = MatrixRuntime(pages)
    runtime.segments.create("x", adapter.contract, states)
    torch.manual_seed(2)
    hidden = torch.randn(L, HIDDEN, dtype=torch.bfloat16, device=dev)
    lengths = (L,)
    states_full = torch.stack([states[m] for m in adapter._head_ids]).unsqueeze(0)

    # warmup (triton autotune) so peak measurement is not polluted
    runtime.execute("x", adapter, NativeRequest(hidden, lengths, False))
    adapter.take_tiled_output()
    torch.cuda.synchronize()

    def run(commit):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        runtime.execute("x", adapter, NativeRequest(hidden, lengths, commit))
        out, _ = adapter.take_tiled_output()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        torch.cuda.reset_peak_memory_stats()
        return out, peak

    q_out, q_peak = run(False)
    q_oracle, _ = block.packed(hidden, states_full, lengths=lengths, commit=False,
                               write_states=states_full)
    query_diff = (q_out.float() - q_oracle.float()).abs().max().item()
    q_window_peak = runtime.last_window_peak

    c_out, c_peak = run(True)
    committed = []
    for mid in adapter._head_ids:
        out = torch.empty(DIM, DIM, device=dev)
        runtime.segments.read_into(
            runtime.segments.active["x"], adapter.contract.descriptors[mid].region, out)
        committed.append(out)
    committed_full = torch.stack(committed).unsqueeze(0)
    c_oracle, c_state = block.packed(hidden, states_full, lengths=lengths, commit=True,
                                     write_states=states_full)
    commit_out_diff = (c_out.float() - c_oracle.float()).abs().max().item()
    commit_state_diff = (committed_full.float() - c_state.float()).abs().max().item()
    c_window_peak = runtime.last_window_peak

    runtime.segments.drop("x")
    pages.collect()
    pages_after_close = len(pages.records)

    passed = (
        query_diff < 1e-3 and commit_out_diff < 1e-3 and commit_state_diff < 1e-3
        and q_window_peak <= window_bytes and c_window_peak <= window_bytes
        and pages_after_close == 0
    )
    result = {
        "passed": passed,
        "window_bytes": window_bytes,
        "query_diff": query_diff,
        "commit_out_diff": commit_out_diff,
        "commit_state_diff": commit_state_diff,
        "query_window_peak": q_window_peak,
        "commit_window_peak": c_window_peak,
        "query_cuda_peak_delta": q_peak,
        "commit_cuda_peak_delta": c_peak,
        "pages_after_close": pages_after_close,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
    assert passed, result


if __name__ == "__main__":
    main()
