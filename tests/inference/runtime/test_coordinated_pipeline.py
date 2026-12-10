"""Actual protected CUDA pipeline and pre-launch fallback accounting."""
import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.native_window_authority import (
    NativeWindowAuthority,
    native_scope,
)
from memt_stack.inference.runtime.state_coordination import (
    CostProfile,
    Operation,
    Owner,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.adapters.update import UpdateExecutionOptions
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update.update_compiler import UpdateSpec


@pytest.mark.parametrize("device,pinned,depth,fail", [
    ("cpu", 0, 1, False),
    ("cuda:0", 0, 1, False),
    ("cuda:0", 64, 2, False),
    ("cuda:0", 64, 2, True),
])
def test_coordinated_pipeline_actual_extents_and_failure(device, pinned, depth, fail):
    cuda = device.startswith("cuda")
    if cuda:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("requires real CUDA")
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=pinned, storage_bytes=4096)
    desc = MatrixDescriptor("float32", (16,), (4,), LayoutDescriptor("logical-c", (0,), 0))
    coords = tuple(np.ndindex(desc.page_grid))
    data = np.arange(16, dtype=np.float32)
    with Runtime.open(device=device, budget=budget) as rt:
        host = rt.page_store.cache.capacity_bytes
        caps = {"hbm": 4096, "host": host, "ssd": 4096}
        c = StateCoordinator(caps, [TenantQuota("a", tuple(caps.items()))],
                             CostProfile("pipeline", (1,) * 8), quantum=128,
                             max_cost=1024, pinned_bytes=pinned)
        rt.configure_backing_tenants({"a": {"host": host, "ssd": 4096}}, authority=c.physical)
        handle = rt.create_matrix(desc, data, tenant_id="a")

        class Policy:
            def validate_output(self, descriptor):
                assert descriptor == desc

            def read_regions(self, output):
                return (ReadRegion(0, output),)

            def workspace_bytes(self, output):
                return 0

        calls = []

        def kernel(inputs, output, workspace, tile, stream, transition):
            calls.append(tile.coordinate)
            ledger = c.physical.snapshot()
            assert c.snapshot()["state"] == "started"
            assert ledger["pools"]["hbm"]["active"] == rt.device_pool.stats().allocated_bytes
            assert ledger["pinned"] == (64 if depth == 2 else 0)
            assert len(c._grant.claims) == (4 if depth == 2 else 1)
            if depth == 2 and len(calls) == 2:
                assert len([v for v in c.snapshot()["pending_events"].values() if v[1] is None]) == 2
            if cuda:
                torch.add(inputs.pages[0], 1, out=output)
            else:
                np.add(inputs.pages[0], 1, out=output)
            if fail and len(calls) == 2:
                raise RuntimeError("pipeline injected failure")

        with handle.snapshot() as old, handle.begin_transaction() as tx:
            tx.reserve_update_pages(coords)
            owner = Owner("a", "session", "1", tx.transaction_id, rt.runtime_id,
                          "native-update", "state", "request")
            work = (16, 64 if cuda else 0, 64 if cuda else 0,
                    0 if cuda else 128, 0, 64, 0, 0)
            op = Operation(owner, "update", old.manifest_id, native_scope(coords), work, 0)
            c.choose((op,))
            class ObservedAuthority(NativeWindowAuthority):
                def authorization_binding(self):
                    assert self.grant is None
                    assert c.snapshot()["state"] == "selected"
                    binding = super().authorization_binding()
                    claims, inputs, outputs, valid = binding
                    assert claims and valid and not inputs and not outputs
                    assert all(c.physical._claims[key].grant is None for key in claims)
                    assert c.physical.snapshot()["pools"]["hbm"]["active"] == rt.device_pool.stats().allocated_bytes
                    return binding

            authority = ObservedAuthority(c, op, revalidate=lambda x: x == op, pipeline_depth=2)
            authority.validate_source(tx, old, coords)
            with pytest.raises(RuntimeError, match="not awaiting authorization"):
                authority.authorization_binding()
            spec = UpdateSpec(desc, tuple(desc.page_valid_region(q) for q in coords))
            options = UpdateExecutionOptions(protected_window=True, pipeline_depth=2,
                                             window_authority=authority)
            if fail:
                with pytest.raises(RuntimeError, match="pipeline injected failure"):
                    tx.stage_update(spec, Policy(), kernel, options=options)
                tx.rollback()
                assert c.snapshot()["frozen"]
                ledger = c.physical.snapshot()
                assert ledger["pools"]["hbm"]["quarantine"] > 0
                assert ledger["pools"]["host"]["quarantine"] == pinned
                assert rt.device_pool.stats().allocated_bytes == 0
                np.testing.assert_array_equal(handle.read(), data)
            else:
                report = tx.stage_update(spec, Policy(), kernel, options=options)
                assert report.depth == depth
                assert authority.receipt.work == work
                assert c.snapshot()["state"] == "idle"
                assert rt.device_pool.stats().allocated_bytes == 0
                assert c.physical.snapshot()["pinned"] == 0
                assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
                assert tx.commit().committed
                np.testing.assert_array_equal(handle.read(), data + 1)
                np.testing.assert_array_equal(handle.read(snapshot=old), data)
