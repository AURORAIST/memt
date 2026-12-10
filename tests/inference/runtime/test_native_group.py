"""Actual allocator tests for the joint pre-launch boundary."""
import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.native_group import NativeGroupLane, prepare_native_group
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
from memt_stack.inference.runtime.tenancy import TenantQuota, TenantQuotaError
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("scenario", ["success", "cancel_before_start", "unknown_event", "second_refused", "stale", "untracked"])
def test_joint_native_prepare_actual_windows(device, scenario):
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=0, storage_bytes=4096)
    desc = MatrixDescriptor("float32", (4,), (4,), LayoutDescriptor("logical-c", (0,), 0))
    coords = ((0,),)
    with Runtime.open(device=device, budget=budget) as rt:
        caps = {"hbm": 4096, "host": rt.page_store.cache.capacity_bytes, "ssd": 4096}
        c = StateCoordinator(caps, [TenantQuota("a", tuple(caps.items()))],
                             CostProfile("group", (1,) * 8), quantum=1024, max_cost=1024)
        rt.configure_backing_tenants({"a": {"host": caps["host"], "ssd": 4096}},
                                     authority=c.physical)
        residency = ResidencyAuthority(rt, c)
        rt.device_residency.configure_residency_authority(residency)
        a = rt.create_matrix(desc, np.arange(4, dtype=np.float32), tenant_id="a")
        b = rt.create_matrix(desc, np.arange(4, dtype=np.float32), tenant_id="a")
        with a.snapshot() as sa, b.snapshot() as sb, a.begin_transaction() as ta, b.begin_transaction() as tb:
            ops = tuple(
                Operation(Owner("a", f"s{i}", "1", tx.transaction_id, rt.runtime_id,
                                "native-update", f"state{i}", f"r{i}"),
                          f"op{i}", snap.manifest_id, native_scope(coords),
                          (4, 0, 0, 0, 0, 0, 0, 0), i)
                for i, (tx, snap) in enumerate(((ta, sa), (tb, sb)))
            )
            group = c.choose_group(ops)
            assert group.operations == ops
            authorities = tuple(
                NativeWindowAuthority(c, op, group=group, residency=residency,
                                      revalidate=lambda candidate, i=i: not (scenario == "stale" and i == 1))
                for i, op in enumerate(ops)
            )
            sizes = (3072, 2048) if scenario == "second_refused" else (512, 512)
            lanes = tuple(
                NativeGroupLane(auth, tx, snap, coords, size, rt.device_pool.alignment)
                for auth, tx, snap, size in zip(authorities, (ta, tb), (sa, sb), sizes, strict=True)
            )
            if scenario == "success":
                with prepare_native_group(group, lanes) as grants:
                    assert len(grants) == 2
                    assert grants[0].claims[0] != grants[1].claims[0]
                    assert c.physical.snapshot()["pools"]["hbm"]["active"] == 1024
                    assert rt.device_pool.stats().allocated_bytes == 1024
                    assert all(
                        lane.state == "authorized" for lane in group._lanes.values()
                    )
                    group.start()
                    for auth in authorities:
                        auth.finish()
                        auth.retire()
                    assert c.snapshot()["state"] == "idle"
            elif scenario == "cancel_before_start":
                with prepare_native_group(group, lanes):
                    assert c.snapshot()["state"] == "group"
                assert c.snapshot()["state"] == "idle"
                assert all(auth.receipt.cancelled for auth in authorities)
            elif scenario == "unknown_event":
                with prepare_native_group(group, lanes) as grants:
                    group.start()
                    group.submit(grants[0], 0, ops[0].upper)
                assert c.snapshot()["frozen"]
                assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] == 1024
                assert rt.device_pool.stats().allocated_bytes == 0
                assert all(tx._device_candidate_failed for tx in (ta, tb))
                ta.rollback()
                tb.rollback()
                return
            else:
                rogue = rt.device_pool.allocate(512, owner="untracked") if scenario == "untracked" else None
                try:
                    error = TenantQuotaError if scenario == "second_refused" else RuntimeError
                    with pytest.raises(error):
                        with prepare_native_group(group, lanes):
                            pytest.fail("failed joint preparation must not yield")
                    assert c.snapshot()["state"] == "idle"
                    assert not c.physical.frozen
                finally:
                    if rogue is not None:
                        rogue.close()
                        rt.device_pool.reap(wait=True)
            assert rt.device_pool.stats().allocated_bytes == 0
            assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
            residency.assert_tracked()
            ta.rollback()
            tb.rollback()
