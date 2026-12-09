"""Real Nano, Flash and Pro block kernels with Host-authoritative TILED pages.

Fixed synthetic parameters validate the three architectures independently of
checkpoint availability. Oracles run first and leave only CPU results behind.
"""

import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import torch

from memt_stack.inference.models.common.matrix_adapter import MemTMatrixAdapter, NativeRequest
from memt_stack.inference.models.deepseek.config import DeepSeekMemoryConfig
from memt_stack.inference.models.deepseek.layer import DeepSeekMemoryBlock
from memt_stack.inference.models.nemotron.config import NemotronMemoryConfig
from memt_stack.inference.models.nemotron.layer import NemotronMemoryBlock
from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.state.geometry import StateGeometry
from memt_stack.inference.runtime.state.page_pool import PagePool


def run(family, buffers):
    torch.manual_seed(19)
    h, d, length = 4, 64, 7
    common = dict(
        hidden_size=h * d, num_heads=h, head_dim=d, layers=(0,), chunk_tokens=128
    )
    if family == "flash":
        block = DeepSeekMemoryBlock(
            DeepSeekMemoryConfig(
                **common,
                q_rank=32,
                kv_rank=16,
                kv_groups=2,
                gate_rank=16,
                norm_eps=1e-6,
                output_softcap=20.0,
            ),
            device="cuda",
        )
        with torch.no_grad():
            block.k_group_up.normal_(std=0.03)
            block.v_group_up.normal_(std=0.03)
    elif family == "pro":
        block = NemotronMemoryBlock(
            NemotronMemoryConfig(
                **common, gate_rank=16, rms_norm_eps=1e-6, output_gate_softcap=20.0
            ),
            device="cuda",
        )
    else:
        block = QwenMemoryBlock(
            QwenMemoryConfig(**common, rms_norm_eps=1e-6, output_gate_softcap=20.0),
            device="cuda",
        )
    hidden = torch.randn(length, h * d, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(1, h, d, d) * 0.01
    observations = []
    with torch.inference_mode():
        for commit in (False, True, True, False):
            source = state.cuda()
            out, updated = block.packed(
                hidden,
                source,
                lengths=(length,),
                commit=commit,
                write_states=source.clone(),
            )
            if commit:
                state = updated.cpu()
            assert torch.isfinite(out).all() and torch.isfinite(state).all(), (
                family,
                "nonfinite oracle",
            )
            observations.append((out.cpu(), state.clone()))
            del source, out, updated
        gc.collect()
        torch.cuda.empty_cache()
        pool = type("Geometry", (), dict(geometry=StateGeometry({0: (1, h, d, d)})))()
        window = 2 * d * d * 4
        adapter = MemTMatrixAdapter(pool, 0, block, tiled_window_bytes=window)
        physical = PagePool((d, d), h * 4, "cpu")
        pages = PageManager(
            {(d, d): h * 4},
            pools={(d, d): physical},
            max_bytes=10 * window,
            scratch_bytes=8 * window,
            device="cuda",
            host_budget_bytes=1 << 25,
            window_bytes=window,
            buffers=buffers,
        )
        runtime = MatrixRuntime(pages)
        # Recreate precisely the initial CPU state without keeping a GPU oracle.
        torch.manual_seed(19)
        # Initial state was generated after model/hidden initialization; use the
        # first query's expected unchanged state rather than reseeding it.
        initial = observations[0][1]
        runtime.segments.create(
            "x",
            adapter.contract,
            {mid: initial[0, i] for i, mid in enumerate(adapter._head_ids)},
        )
        for index, commit in enumerate((False, True, True, False)):
            runtime.execute("x", adapter, NativeRequest(hidden, (length,), commit))
            out, _ = adapter.take_tiled_output()
            assert torch.equal(out.cpu(), observations[index][0]), (
                family,
                buffers,
                index,
                "output",
                (out.cpu().float() - observations[index][0].float()).abs().max().item(),
            )
            for i, mid in enumerate(adapter._head_ids):
                got = torch.empty(d, d)
                runtime.segments.read_into(
                    runtime.segments.active["x"],
                    adapter.contract.descriptors[mid].region,
                    got,
                )
                assert torch.equal(got, observations[index][1][0, i]), (
                    family,
                    buffers,
                    index,
                    "state",
                )
        base = runtime.segments.active["x"]
        execute = adapter.execute_stage
        for _ in range(4):
            stages = [0]

            def fail_after_work(bindings, request, stage):
                execute(bindings, request, stage)
                stages[0] += 1
                if stages[0] == 2:
                    raise RuntimeError("injected stage failure")

            try:
                with patch.object(adapter, "execute_stage", fail_after_work):
                    runtime.execute(
                        "x", adapter, NativeRequest(hidden, (length,), True)
                    )
            except RuntimeError as error:
                assert str(error) == "injected stage failure"
            else:
                raise AssertionError("Fault injection did not run")
            adapter.discard_tiled_output()
            pages.replicas.drain()
            assert runtime.segments.active["x"] is base
            assert not pages.replicas._live and not pages.replicas.quarantine
        metrics = pages.metrics()
        runtime.segments.drop("x")
        runtime.collect()
        assert (
            not pages.records
            and not pages.replicas._live
            and not pages.replicas.quarantine
        )
    return dict(family=family, buffers=buffers, checks=4, exact=True, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for family in ("nano", "flash", "pro"):
        for buffers in (1, 2):
            results.append(run(family, buffers))
            print(f"Passed {family} buffers={buffers}", flush=True)
    args.output.write_text(
        json.dumps(dict(passed=True, results=results), indent=2) + "\n"
    )
