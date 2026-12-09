"""C0 numerical anchor after C2: managed layouts vs the original dense algebra.

Both physical backends use MatrixStep -> MemTMatrixAdapter. The independent
block.packed oracle preserves the original initial state, inputs and exact-zero
assertions after removal of the old slot and direct-page executor paths.

Run: PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python tests/integration/path_equivalence.py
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


def make_block(seed=11):
    torch.manual_seed(seed)
    cfg = QwenMemoryConfig(
        hidden_size=HIDDEN,
        num_heads=HEADS,
        head_dim=DIM,
        layers=(0,),
        rms_norm_eps=1e-6,
        chunk_tokens=CHUNK,
        output_gate_softcap=20.0,
    )
    return QwenMemoryBlock(cfg, device="cuda").eval()


class Run:
    """One live execution path, driven through the production step lifecycle."""

    def __init__(self, block, *, paged):
        # P3 must stay on the FULL path; TILED is exercised elsewhere.
        os.environ.pop("MEMT_TILED_WINDOW_BYTES", None)
        self.block = block
        self.pool = PagedStatePool(
            {0: (1, HEADS, DIM, DIM)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cuda",
            gpu_slots=5,
            backend_layout="paged" if paged else "contiguous",
        )
        self.runtime = MemoryRuntime(self.pool)
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")

    def slot(self):
        self.sessions.states.materialize(self.sessions.sessions["a"])
        return self.sessions.states.resolve(
            self.sessions.sessions["a"]
        ).physical.slot_id

    def write_state(self, value):
        self.runtime.pool.write_layer(self.slot(), 0, value)

    def read_state(self):
        return self.runtime.pool.read_layer(self.slot(), 0).clone()

    def _run(self, rid, hidden, commit):
        self.runtime.begin(batch([rid], [len(hidden)]))
        output = torch.empty(
            len(hidden), self.block.value_dim, dtype=hidden.dtype, device=hidden.device
        )
        self.runtime.run_layer(0, hidden, output, self.block)
        self.runtime.finish(True)
        return output

    def commit(self, hidden, nonce="r1"):
        self.sessions.begin("a", "t")
        rid = f"memt|a|commit:{len(hidden)}|{nonce}"
        self.sessions.prepare(rid, "t")
        out = self._run(rid, hidden, True)
        self.sessions.fence("a")
        self.sessions.publish("a", "t")
        return out

    def query(self, hidden, nonce="q1"):
        rid = f"memt|a|query|{nonce}"
        self.sessions.prepare(rid)
        return self._run(rid, hidden, False)

    def path_label(self):
        layout = self.pool.backend_layout
        bridged = self.runtime._matrix_bridge is not None
        return f"{layout}/{'+matrix' if bridged else 'direct'}"

    def close(self):
        self.runtime.close()


def main():
    assert torch.cuda.is_available(), "CUDA required"
    block = make_block()

    torch.manual_seed(5)
    init = torch.randn(1, HEADS, DIM, DIM, device="cuda") * 0.01
    torch.manual_seed(7)
    c_hidden = torch.randn(6, HIDDEN, dtype=torch.bfloat16, device="cuda")
    q_hidden = torch.randn(3, HIDDEN, dtype=torch.bfloat16, device="cuda")

    configs = [
        ("contiguous_backend_matrix", dict(paged=False)),
        ("paged_backend_matrix", dict(paged=True)),
    ]

    commit_out, state = block.packed(
        c_hidden,
        init.clone(),
        lengths=(len(c_hidden),),
        commit=True,
        write_states=init.clone(),
    )
    query_out, _ = block.packed(
        q_hidden,
        state,
        lengths=(len(q_hidden),),
        commit=False,
        write_states=state,
    )
    results = {
        "dense_algebra_oracle": {
            "path": "block.packed/reference",
            "commit_out": commit_out.clone(),
            "state": state.clone(),
            "query_out": query_out.clone(),
        }
    }
    for name, kwargs in configs:
        run = Run(block, **kwargs)
        run.write_state(init)
        commit_out = run.commit(c_hidden)
        committed = run.read_state()
        query_out = run.query(q_hidden)
        results[name] = {
            "path": run.path_label(),
            "commit_out": commit_out.clone(),
            "state": committed.clone(),
            "query_out": query_out.clone(),
        }
        run.close()

    base = results["dense_algebra_oracle"]
    report = {}
    for name, item in results.items():
        report[name] = {
            "path": item["path"],
            "commit_out_diff": (item["commit_out"].float() - base["commit_out"].float())
            .abs()
            .max()
            .item(),
            "state_diff": (item["state"].float() - base["state"].float())
            .abs()
            .max()
            .item(),
            "query_out_diff": (item["query_out"].float() - base["query_out"].float())
            .abs()
            .max()
            .item(),
        }

    passed = all(
        max(v["commit_out_diff"], v["state_diff"], v["query_out_diff"]) == 0.0
        for v in report.values()
    )
    print(json.dumps({"passed": passed, "paths": report}, indent=2))
    assert passed, report


if __name__ == "__main__":
    main()
