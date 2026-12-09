"""Atomic root/model publication, scoped invalidation and failure boundaries."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from memt_stack.inference.runtime.matrix.compatibility import SchemaTransform
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.invalidation import InvalidationCoordinator
from memt_stack.inference.runtime.matrix.pages import PageManager
from tests.inference.matrix.adapters import DynamicMatrixAdapter


def setup():
    pages = PageManager({(2, 2): 64}, max_bytes=100_000)
    runtime = MatrixRuntime(pages)
    contract = DynamicMatrixAdapter((4, 4), (2, 2)).contract
    values = {"matrix": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    runtime.segments.create("x", contract, values)
    return runtime, contract, values, InvalidationCoordinator(runtime.segments)


def test_multi_object_invalidation_fence_failure_preserves_entire_set():
    runtime, contract, _, coordinator = setup()
    runtime.segments.create("y", contract)
    before = dict(runtime.segments.active)
    with patch.object(runtime.pages, "fence", side_effect=OSError("unconfirmed")):
        with pytest.raises(OSError):
            coordinator.invalidate("x", "global", "changed")
    assert runtime.segments.active == before
    coordinator.invalidate("x", "global", "changed")
    assert not runtime.segments.active
    assert not runtime.pages.records


def test_verified_conversion_publishes_data_schema_and_generation_together():
    runtime, contract, values, coordinator = setup()
    target = replace(
        contract, compatibility=replace(contract.compatibility, schema="transpose")
    )
    runtime.segments.policy.register(
        SchemaTransform(contract.compatibility.schema, "transpose", axis_order=(1, 0))
    )
    original = runtime.segments.active["x"]
    with runtime.segments.snapshot("x") as old:
        root = coordinator.convert_and_publish(
            "x", target, expected={"matrix": values["matrix"].T}
        )
        assert root.generation == original.generation + 1
        assert root.compatibility == target.compatibility
        out = torch.empty(4, 4)
        runtime.segments.read_into(root, target.matrices[0].region, out)
        assert torch.equal(out, values["matrix"].T)
        runtime.segments.read_into(old, contract.matrices[0].region, out)
        assert torch.equal(out, values["matrix"])


def test_conversion_failure_and_rebuild_failure_keep_old_root_and_page_count():
    runtime, contract, _, coordinator = setup()
    before, count = runtime.segments.active["x"], len(runtime.pages.records)
    target = replace(
        contract, compatibility=replace(contract.compatibility, model_id="new-model")
    )
    with pytest.raises(ValueError):
        coordinator.convert_and_publish(
            "x", target, expected={"matrix": torch.ones(4, 4)}
        )
    assert runtime.segments.active["x"] is before

    def fail():
        raise OSError("before publication")

    with pytest.raises(OSError):
        coordinator.rebuild(
            "x", target, source=lambda _: {"matrix": torch.ones(4, 4)}, hook=fail
        )
    assert runtime.segments.active["x"] is before
    assert len(runtime.pages.records) == count
    new = coordinator.rebuild(
        "x", target, source=lambda _: {"matrix": torch.ones(4, 4)}
    )
    assert new.compatibility.model_id == "new-model"


def test_concurrent_root_change_cannot_be_overwritten_by_rebuild():
    runtime, contract, _, coordinator = setup()

    def replace_during_build():
        base = runtime.segments.active["x"]
        runtime.segments.publish("x", base, base.descriptors, base.table)

    with pytest.raises(RuntimeError, match="Base root changed"):
        coordinator.rebuild(
            "x",
            contract,
            source=lambda _: {"matrix": torch.ones(4, 4)},
            hook=replace_during_build,
        )
    assert runtime.segments.active["x"].generation == 1
    assert set(runtime.segments.active) == {"x"}


def test_live_layer_rejects_replacement_model_before_reusing_state():
    from memt_stack.inference.models.qwen.config import QwenMemoryConfig
    from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
    from memt_stack.inference.runtime.execution.executor import MemoryRuntime
    from memt_stack.inference.runtime.state.paged import PagedStatePool

    cfg = QwenMemoryConfig(
        hidden_size=2,
        num_heads=1,
        head_dim=2,
        layers=(0,),
        rms_norm_eps=1e-6,
        chunk_tokens=4,
        output_gate_softcap=20.0,
    )
    runtime = MemoryRuntime(
        PagedStatePool(
            {0: (1, 1, 2, 2)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cpu",
        )
    )
    first, replacement = (
        QwenMemoryBlock(cfg, device="cpu"),
        QwenMemoryBlock(cfg, device="cpu"),
    )
    runtime.matrix_adapter(0, first)
    with pytest.raises(RuntimeError, match="bound model"):
        runtime.matrix_adapter(0, replacement)
    runtime.close()
