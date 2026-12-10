"""TILED head-subset streaming vs FULL_WORKING_SET equivalence (CPU reference).

Reuses the real QwenMemoryBlock reference ops and the generic MatrixRuntime
windowed driver. Proves numerical equivalence, window-budget enforcement, and
leak-free close, mirroring the GPU spike that produced diff 0.0.
"""

import pytest
import torch

from memt_stack.inference.models.common.matrix_adapter import MemTMatrixAdapter, NativeRequest
from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime, MatrixStep
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.state.geometry import StateGeometry

H, DIM, L = 2, 8, 4
HIDDEN = H * DIM


def _pool():
    return type("P", (), {"geometry": StateGeometry({0: (1, H, DIM, DIM)})})()


def _block():
    torch.manual_seed(0)
    cfg = QwenMemoryConfig(
        hidden_size=HIDDEN,
        num_heads=H,
        head_dim=DIM,
        layers=(0,),
        rms_norm_eps=1e-6,
        chunk_tokens=16,
        output_gate_softcap=20.0,
    )
    return QwenMemoryBlock(cfg, device="cpu").float()


def _adapter(block, window_bytes):
    return MemTMatrixAdapter(_pool(), 0, block, tiled_window_bytes=window_bytes)


def _setup(adapter):
    torch.manual_seed(1)
    states = {mid: torch.randn(DIM, DIM, dtype=torch.float32) for mid in adapter._head_ids}
    pages = PageManager({(DIM, DIM): 64}, max_bytes=10**9, scratch_bytes=10**7)
    runtime = MatrixRuntime(pages)
    runtime.segments.create("x", adapter.contract, states)
    return runtime, pages, states


def _hidden(block):
    torch.manual_seed(2)
    return torch.randn(L, HIDDEN, dtype=next(block.parameters()).dtype)


def test_tiled_query_matches_full():
    block = _block()
    per_head = DIM * DIM * 4
    # window < full working set (H*per_head) -> forces >=2 query stages.
    adapter = _adapter(block, per_head)
    assert adapter._tiled_enabled
    runtime, pages, states = _setup(adapter)
    # AC-P3: the query plan must actually fan out to multiple windows.
    assert len(adapter._plans[False].access.stages) >= 2
    hidden = _hidden(block)
    lengths = (L,)

    runtime.execute("x", adapter, NativeRequest(hidden, lengths, False))
    tiled_out, _ = adapter.take_tiled_output()

    states_full = torch.stack([states[m] for m in adapter._head_ids]).unsqueeze(0)
    oracle_out, _ = block.packed(
        hidden, states_full, lengths=lengths, commit=False, write_states=states_full
    )
    diff = (tiled_out.float() - oracle_out.float()).abs().max().item()
    assert diff == pytest.approx(0.0, abs=1e-5), diff
    assert runtime.last_window_peak <= per_head
    runtime.segments.drop("x")
    pages.collect()
    assert not pages.records


def test_tiled_commit_matches_full():
    block = _block()
    per_head = DIM * DIM * 4
    adapter = _adapter(block, per_head * 2)
    runtime, pages, states = _setup(adapter)
    hidden = _hidden(block)
    lengths = (L,)
    states_full = torch.stack([states[m] for m in adapter._head_ids]).unsqueeze(0)

    runtime.execute("x", adapter, NativeRequest(hidden, lengths, True))
    tiled_out, _ = adapter.take_tiled_output()

    committed = []
    for mid in adapter._head_ids:
        out = torch.empty(DIM, DIM)
        runtime.segments.read_into(
            runtime.segments.active["x"], adapter.contract.descriptors[mid].region, out
        )
        committed.append(out)
    committed_full = torch.stack(committed).unsqueeze(0)

    oracle_out, oracle_state = block.packed(
        hidden, states_full, lengths=lengths, commit=True, write_states=states_full
    )
    assert (tiled_out.float() - oracle_out.float()).abs().max().item() == pytest.approx(
        0.0, abs=1e-5
    )
    assert (committed_full - oracle_state).abs().max().item() == pytest.approx(0.0, abs=1e-5)
    runtime.segments.drop("x")
    pages.collect()
    assert not pages.records


def test_tiled_budget_rejects_too_small_window():
    block = _block()
    per_head = DIM * DIM * 4
    # commit needs read snapshot + candidate = 2 * per_head per stage; give less.
    adapter = _adapter(block, per_head)  # only 1 head of read budget
    runtime, pages, states = _setup(adapter)
    hidden = _hidden(block)
    with pytest.raises(MemoryError):
        runtime.execute("x", adapter, NativeRequest(hidden, (L,), True))
    runtime.segments.drop("x")
    pages.collect()
    assert not pages.records


def test_tiled_disabled_by_default():
    block = _block()
    adapter = MemTMatrixAdapter(_pool(), 0, block)  # no window -> FULL_WORKING_SET
    assert not adapter._tiled_enabled
    from memt_stack.inference.runtime.matrix.plans import ExecutionMode

    assert adapter.contract.modes == (ExecutionMode.FULL_WORKING_SET,)


def test_tiled_window_bytes_attributed_to_request():
    """AC-P8: window load bytes and the concurrent scratch peak land in the
    request ledger with the correct request_id (dense-read TILED path)."""
    from memt_stack.inference.runtime.matrix.ledger import Ledger

    block = _block()
    per_head = DIM * DIM * 4
    adapter = _adapter(block, per_head)  # query fans out to >=2 stages
    ledger = Ledger()
    torch.manual_seed(1)
    states = {mid: torch.randn(DIM, DIM) for mid in adapter._head_ids}
    pages = PageManager({(DIM, DIM): 64}, max_bytes=10**9, scratch_bytes=10**7, ledger=ledger)
    runtime = MatrixRuntime(pages, ledger=ledger)
    runtime.segments.create("x", adapter.contract, states)
    hidden = _hidden(block)
    runtime.execute("x", adapter, NativeRequest(hidden, (L,), False), request_id="req-tiled")
    adapter.take_tiled_output()
    req = ledger.snapshot()["by_request"]["req-tiled"]
    # Every head is loaded once into scratch across the query stages.
    assert req["copied_bytes"] == per_head * H
    # Concurrent window residency peak is one head (query: one head per stage).
    assert req["scratch_peak_bytes"] == per_head
    runtime.segments.drop("x")
    pages.collect()
    assert not pages.records


class _StageAdapter:
    """Minimal TILED adapter with a cross-stage candidate dependency, used to
    instrument MatrixStep.run_tiled ordering and read_candidate visibility."""

    def __init__(self, region):
        self.region = region
        self.order = []
        self.observed = None

    def plan(self, descriptors, request):
        from memt_stack.inference.runtime.matrix.plans import (
            AccessPlan,
            ExecutionMode,
            ExecutionStage,
            OperationPlan,
            UpdatePlan,
        )

        region = self.region
        s0 = ExecutionStage("s0", (), reads=(region,), writes=(region,))
        s1 = ExecutionStage("s1", ("s0",), reads=(region,), writes=(region,))
        access = AccessPlan(
            reads=(region,),
            writes=(region,),
            stages=(s0, s1),
            scratch_bytes=1024,
            mode=ExecutionMode.TILED,
            window_bytes=1024,
        )
        return OperationPlan(access, UpdatePlan((region,)))

    def execute_stage(self, bindings, request, stage):
        self.order.append(stage.name)
        if stage.name == "s0":
            previous = bindings.read(self.region)
            bindings.write(self.region, previous + 1)
            bindings.mark_written()
        else:
            candidate = bindings.read_candidate(self.region)
            self.observed = candidate.clone()
            bindings.write(self.region, candidate + 1)
            bindings.mark_written()


def test_run_tiled_stage_order_and_candidate_visibility():
    """AC-P6: the production MatrixStep.run_tiled drives stages in topological
    order and a dependent stage sees the prior stage's candidate via
    read_candidate. Uses the live step's own snapshot/transaction + commit."""
    from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
    from memt_stack.inference.runtime.matrix.contract import MemoryContract
    from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
    from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan

    descriptor = MatrixDescriptor("m", (2, 2), (2, 2))
    contract = MemoryContract(
        (descriptor,), CompatibilityDescriptor("m", "dense-fp32-v1", "replace-v1", ())
    )
    pages = PageManager({(2, 2): 64}, max_bytes=10**9, scratch_bytes=10**7)
    runtime = MatrixRuntime(pages)
    runtime.segments.create("x", contract, {"m": torch.zeros(2, 2)})
    # The write target must exist before add_writer, mirroring how the live pool
    # allocates a candidate slot (take_slot -> matrix_delegate.create).
    runtime.segments.create("y", contract, {"m": torch.zeros(2, 2)})
    region = descriptor.region
    step = MatrixStep(runtime, AccessPlan((region,), (region,)))
    step.add_writer("x", "y", UpdatePlan((region,)))
    adapter = _StageAdapter(region)
    step.run_tiled(adapter, "x", "y", None)
    step.commit()

    assert adapter.order == ["s0", "s1"]
    # s1 must observe s0's candidate write (0 + 1), proving read_candidate works.
    assert torch.all(adapter.observed == 1)
    final = torch.empty(2, 2)
    runtime.segments.read_into(runtime.segments.active["y"], region, final)
    assert torch.all(final == 2)  # published state = initial + 2
    step.close()
    runtime.segments.drop("x")
    runtime.segments.drop("y")
    pages.collect()
    assert not pages.records
