"""Real allocator evidence, not simulated HBM counters."""
import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.residency_authority import ResidencyAuthority
from memt_stack.inference.runtime.state_coordination import (
    CostProfile,
    Operation,
    Owner,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota, TenantQuotaError
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import PageResidencyBusy


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_resident_claim_survives_lease_and_retires_with_actual_extent(device):
    if device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=0, storage_bytes=4096)
    with Runtime.open(device=device, budget=budget) as rt:
        caps = {"hbm": 4096, "host": rt.page_store.cache.capacity_bytes, "ssd": 4096}
        c = StateCoordinator(
            caps, [TenantQuota("a", (("hbm", 16), ("ssd", 2048))),
                   TenantQuota("b", (("hbm", 2048), ("ssd", 2048)))],
            CostProfile("resident-test", (1,) * 8), quantum=16, max_cost=4096,
        )
        rt.configure_backing_tenants(
            {tenant: {tier: caps[tier] for tier in ("host", "ssd")} for tenant in ("a", "b")},
            authority=c.physical,
        )
        authority = ResidencyAuthority(rt, c)
        manager = rt.device_residency
        manager.configure_residency_authority(authority)
        descriptor = MatrixDescriptor("float32", (8,), (4,), LayoutDescriptor("logical-c", (0,), 0))
        a = rt.create_matrix(descriptor, np.arange(8, dtype=np.float32), tenant_id="a")
        b = rt.create_matrix(descriptor, np.arange(8, dtype=np.float32), tenant_id="b")
        with a.snapshot() as sa, b.snapshot() as sb:
            with rt._metadata_lock:
                first = a._resolve_page_version((0,), sa)
                second = a._resolve_page_version((1,), sa)
                peer = b._resolve_page_version((0,), sb)
            lease = manager.lease_page(first)
            assert c.physical.snapshot()["roles"][("hbm", "resident")] == 16
            assert rt.device_pool.stats().allocated_bytes == 16
            with pytest.raises(PageResidencyBusy):
                manager.evict(first.page_version_id)
            lease.close(wait=True)
            manager.reap(wait=True)
            assert rt.device_pool.stats().allocated_bytes == 16
            assert c.physical.snapshot()["pools"]["hbm"]["active"] == 16
            # Repeated read grants use the same allocation without H2D.
            old = manager.stats().upload_bytes
            owner = Owner("a", "alice", "1", "query", rt.runtime_id,
                          "native-query-resident", "state", "rid")
            op = Operation(owner, "read", sa.manifest_id, first.page_version_id,
                           (4, 0, 0, 0, 0, 0, 0, 0), 0)
            outputs = []
            def consume(view):
                assert c.snapshot()["state"] == "started"
                outputs.append(view.detach().cpu().numpy().copy()
                               if device.startswith("cuda") else view.copy())
            for _ in range(2):
                receipt = authority.read(op, first, consume, revalidate=lambda candidate: candidate == op)
                assert receipt.work == op.upper
                assert c.snapshot()["state"] == "idle"
                assert c.physical.snapshot()["pools"]["hbm"]["active"] == 16
            assert manager.stats().upload_bytes == old
            for result in outputs:
                np.testing.assert_array_equal(result, np.arange(4, dtype=np.float32))
            with pytest.raises(TenantQuotaError):
                manager.prefetch(second)
            assert not c.physical.frozen
            manager.prefetch(peer)
            assert rt.device_pool.stats().allocated_bytes == 32
            assert c.physical.snapshot()["pools"]["hbm"]["active"] == 32
            authority.assert_tracked()
            # Same-size extents cannot mask a wrong allocation identity.
            record = authority._resident[first.page_version_id]
            key = record.key
            record.key = authority._resident[peer.page_version_id].key
            try:
                with pytest.raises(RuntimeError, match="untracked or uncertain"):
                    authority.assert_tracked()
            finally:
                record.key = key
            authority.assert_tracked()
            assert authority.reclaim_one("a", own_only=True)
            assert manager.get_replica(first.page_version_id) is None
            assert manager.get_replica(peer.page_version_id) is not None
            assert not authority.reclaim_one("a", own_only=True)
            assert rt.device_pool.stats().allocated_bytes == 16
            manager.prefetch(second)
            assert rt.device_pool.stats().allocated_bytes == 32
            assert c.physical.snapshot()["pools"]["hbm"]["active"] == 32
        # GC uses the same retirement hook as explicit eviction.
        rt.delete_matrix(a)
        rt.delete_matrix(b)
        assert rt.device_pool.stats().allocated_bytes == 0
        assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
        assert not authority._resident
