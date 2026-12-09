"""Live-path TILED routing proof on GPU.

Builds a real PagedStatePool + MemoryRuntime and runs a
single-object query and commit through the production step lifecycle twice:
once with MEMT_TILED_WINDOW_BYTES unset (existing FULL_WORKING_SET matrix path)
and once with it set (new MatrixStep.run_tiled head-subset path). Asserts the
two produce identical residual outputs and published states, that the TILED
branch actually ran, and that its pinned-window peak stays within budget.

Run: PYTHONPATH=. MEMT_TILED_WINDOW_BYTES=... python tests/integration/memt_live_tiled.py
"""
import json
import os

import torch

from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import batch

HEADS, DIM, HIDDEN, CHUNK = 2, 4, 8, 4
PER_HEAD = DIM * DIM * 4
WINDOW = PER_HEAD * 2  # commit: 1 head/stage (read+candidate); query: 2 heads/stage


def make_block(seed=11):
    torch.manual_seed(seed)
    cfg = QwenMemoryConfig(
        hidden_size=HIDDEN, num_heads=HEADS, head_dim=DIM, layers=(0,),
        rms_norm_eps=1e-6, chunk_tokens=CHUNK, output_gate_softcap=20.0,
    )
    return QwenMemoryBlock(cfg, device="cuda").eval()


class Live:
    def __init__(self, block, window_bytes):
        if window_bytes:
            os.environ["MEMT_TILED_WINDOW_BYTES"] = str(window_bytes)
        else:
            os.environ.pop("MEMT_TILED_WINDOW_BYTES", None)
        self.block = block
        self.pool = PagedStatePool(
            {0: (1, HEADS, DIM, DIM)},
            max_sessions_per_rank=2, max_inflight_commits_per_rank=1,
            device="cuda", gpu_slots=5,
        )
        self.runtime = MemoryRuntime(self.pool)
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")

    def slot(self):
        self.sessions.states.materialize(self.sessions.sessions["a"])
        return self.sessions.states.resolve(self.sessions.sessions["a"]).physical.slot_id

    def write_state(self, value):
        self.runtime.pool.write_layer(self.slot(), 0, value)

    def read_state(self):
        return self.runtime.pool.read_layer(self.slot(), 0)

    def query(self, hidden, nonce="q1"):
        rid = f"memt|a|query|{nonce}"
        self.sessions.prepare(rid)
        self.runtime.begin(batch([rid], [len(hidden)]))
        output = torch.empty(len(hidden), self.block.value_dim,
                             dtype=hidden.dtype, device=hidden.device)
        self.runtime.run_layer(0, hidden, output, self.block)
        peak = getattr(self.runtime._matrix_step, "last_window_peak", 0)
        self.runtime.finish(True)
        return output, peak

    def commit(self, hidden, nonce="r1"):
        self.sessions.begin("a", "t")
        rid = f"memt|a|commit:{len(hidden)}|{nonce}"
        self.sessions.prepare(rid, "t")
        self.runtime.begin(batch([rid], [len(hidden)]))
        output = torch.empty(len(hidden), self.block.value_dim,
                             dtype=hidden.dtype, device=hidden.device)
        self.runtime.run_layer(0, hidden, output, self.block)
        peak = getattr(self.runtime._matrix_step, "last_window_peak", 0)
        self.runtime.finish(True)
        self.sessions.fence("a")
        self.sessions.publish("a", "t")
        return output, peak

    def close(self):
        self.runtime.close()


def main():
    assert torch.cuda.is_available(), "CUDA required"
    block = make_block()
    torch.manual_seed(5)
    init = torch.randn(1, HEADS, DIM, DIM, device="cuda") * 0.01
    torch.manual_seed(7)
    q_hidden = torch.randn(3, HIDDEN, dtype=torch.bfloat16, device="cuda")
    c_hidden = torch.randn(6, HIDDEN, dtype=torch.bfloat16, device="cuda")

    # query: window = one head -> multiple query stages, vs FULL from same init.
    full_q = Live(block, 0)
    full_q.write_state(init)
    fq, _ = full_q.query(q_hidden)
    tiled_q = Live(block, PER_HEAD)
    tiled_q.write_state(init)
    tq, q_peak = tiled_q.query(q_hidden)
    q_stages = len(tiled_q.runtime._matrix_adapters[0]._plans[False].access.stages)

    # commit: window = two heads -> multiple commit stages, vs FULL from same init.
    full_c = Live(block, 0)
    full_c.write_state(init)
    fc, _ = full_c.commit(c_hidden)
    fstate = full_c.read_state().clone()
    tiled_c = Live(block, WINDOW)
    tiled_c.write_state(init)
    tc, c_peak = tiled_c.commit(c_hidden)
    tstate = tiled_c.read_state().clone()
    c_stages = len(tiled_c.runtime._matrix_adapters[0]._plans[True].access.stages)

    query_diff = (tq.float() - fq.float()).abs().max().item()
    commit_out_diff = (tc.float() - fc.float()).abs().max().item()
    commit_state_diff = (tstate.float() - fstate.float()).abs().max().item()

    passed = (
        query_diff < 1e-3 and commit_out_diff < 1e-3 and commit_state_diff < 1e-3
        and 0 < q_peak <= PER_HEAD and 0 < c_peak <= WINDOW
        and q_stages >= 2 and c_stages >= 2
    )
    result = {
        "passed": passed,
        "query_window_bytes": PER_HEAD,
        "commit_window_bytes": WINDOW,
        "query_stages": q_stages,
        "commit_stages": c_stages,
        "query_diff": query_diff,
        "commit_out_diff": commit_out_diff,
        "commit_state_diff": commit_state_diff,
        "query_window_peak": q_peak,
        "commit_window_peak": c_peak,
        "tiled_branch_ran": bool(q_peak > 0 and c_peak > 0),
    }
    print(json.dumps(result, indent=2))
    for live in (full_q, tiled_q, full_c, tiled_c):
        live.close()
    assert passed, result


if __name__ == "__main__":
    main()
