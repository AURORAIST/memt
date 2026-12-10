"""Real extent identity across private staging, CAS and resident adoption."""
import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.native_window_authority import (
    NativeWindowAuthority,
    native_scope,
)
from memt_stack.inference.runtime.matrix.residency_authority import ResidencyAuthority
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


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("pages,commit,retained", [
    (1, True, 1), (1, False, 1), (1, True, 0),
    (2, True, 2), (2, False, 2), (2, True, 1), (2, True, 0),
])
def test_candidate_claim_moves_without_copy_or_refund(device, pages, commit, retained):
    cuda = device.startswith("cuda")
    if cuda:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("requires real CUDA")
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=0, storage_bytes=4096)
    desc = MatrixDescriptor("float32", (4 * pages,), (4,), LayoutDescriptor("logical-c", (0,), 0))
    data = np.arange(4 * pages, dtype=np.float32)
    with Runtime.open(device=device, budget=budget) as rt:
        host = rt.page_store.cache.capacity_bytes
        caps = {"hbm": 4096, "host": host, "ssd": 4096}
        # CPU and CUDA use different DevicePool alignment. Match the
        # protected plan's input/output layout, not a CUDA-only constant.
        alignment = max(rt.device_pool.alignment, np.dtype(desc.dtype).alignment)
        window_bytes = ((16 + alignment - 1) // alignment) * alignment + 16
        quota = dict(caps)
        quota["hbm"] = window_bytes + 16 * retained
        c = StateCoordinator(caps, [TenantQuota("a", tuple(quota.items()))],
                             CostProfile("cot", (1,) * 8), quantum=128, max_cost=1024)
        rt.configure_backing_tenants({"a": {"host": host, "ssd": 4096}}, authority=c.physical)
        residency = ResidencyAuthority(rt, c)
        manager = rt.device_residency
        manager.configure_residency_authority(residency)
        rt.retain_backed_outputs = True
        handle = rt.create_matrix(desc, data, tenant_id="a")
        coords = tuple((i,) for i in range(pages))

        class Policy:
            def validate_output(self, descriptor):
                assert descriptor == desc

            def read_regions(self, output):
                return (ReadRegion(0, output),)

            def workspace_bytes(self, output):
                return 0

        def kernel(inputs, output, workspace, tile, stream, transition):
            assert c.physical.snapshot()["roles"].get(("hbm", "candidate"), 0) == 16 * retained
            if cuda:
                torch.add(inputs.pages[0], 1, out=output)
            else:
                np.add(inputs.pages[0], 1, out=output)

        with handle.snapshot() as old, handle.begin_transaction() as tx:
            tx.reserve_update_pages(coords)
            owner = Owner("a", "session", "1", tx.transaction_id, rt.runtime_id,
                          "native-update", "state", "request")
            size = 16 * pages
            work = (4 * pages, size if cuda else 0, size if cuda else 0,
                    0 if cuda else 2 * size, 0, size, 0, 0)
            op = Operation(owner, "update", old.manifest_id, native_scope(coords), work, 0)
            c.choose((op,))
            authority = NativeWindowAuthority(c, op, revalidate=lambda x: x == op,
                                              residency=residency, retain_output=True)
            authority.validate_source(tx, old, coords)
            spec = UpdateSpec(desc, tuple(desc.page_valid_region(q) for q in coords))
            report = tx.stage_update(spec, Policy(), kernel, options=UpdateExecutionOptions(
                protected_window=True, window_authority=authority))
            assert report.retained_outputs == retained
            residency.assert_tracked()
            if not retained:
                assert not residency._candidates and not residency._outputs
                assert rt.device_pool.stats().allocated_bytes == 0
                assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
                assert tx.commit().committed
                np.testing.assert_array_equal(handle.read(), data + 1)
                np.testing.assert_array_equal(handle.read(snapshot=old), data)
                return
            assert len(residency._candidates) == retained
            identities = {
                key.coordinate: (record.key, record.claim)
                for key, record in residency._candidates.items()
            }
            assert set(identities) == set(coords[:retained])
            assert c.physical.snapshot()["roles"] == {("hbm", "candidate"): 16 * retained}
            np.testing.assert_array_equal(handle.read(snapshot=old), data)
            np.testing.assert_array_equal(handle.read(), data)
            if not commit:
                tx.rollback()
                assert rt.device_pool.stats().allocated_bytes == 0
                assert not residency._candidates
                assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
            else:
                before = manager.stats().upload_bytes
                result = tx.commit()
                assert result.committed and not result.cleanup_errors
                with handle.snapshot() as snap:
                    assert c.physical.snapshot()["roles"] == {("hbm", "resident"): 16 * retained}
                    for coordinate, identity in identities.items():
                        version = handle._resolve_page_version(coordinate, snap)
                        resident = residency._resident[version.page_version_id]
                        assert (resident.key, resident.claim) == identity
                        with manager.lease_page(version) as lease:
                            view = lease.view()
                            actual = view.detach().cpu().numpy().copy() if cuda else view.copy()
                        start = 4 * coordinate[0]
                        np.testing.assert_array_equal(actual, data[start:start + 4] + 1)
                    assert manager.stats().upload_bytes == before
                np.testing.assert_array_equal(handle.read(), data + 1)
                np.testing.assert_array_equal(handle.read(snapshot=old), data)
        rt.delete_matrix(handle)
        rt.collect_garbage()
        assert not residency._resident and not residency._candidates
        assert rt.device_pool.stats().allocated_bytes == 0
        assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
