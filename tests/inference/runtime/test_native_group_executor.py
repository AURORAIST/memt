"""Two real transactions, independent staged state and shared CUDA resources."""
import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.native_group_executor import (
    NativeGroupUpdate,
    stage_native_group,
)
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
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update.update_admission import UpdateAdmission
from memt_stack.matrix_memory.planning.update.update_compiler import (
    UpdateSpec,
    compile_snapshot_update,
)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_single_lane_group_stages_one_transaction(device):
    """The non-joint deep path reuses GrantGroup with exactly one operation."""
    cuda = device.startswith("cuda")
    if cuda:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
    pinned = 64 if cuda else 0
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=pinned, storage_bytes=4096)
    desc = MatrixDescriptor("float32", (8,), (4,), LayoutDescriptor("logical-c", (0,), 0))
    coords = ((0,), (1,))
    data = np.arange(8, dtype=np.float32)
    with Runtime.open(device=device, budget=budget) as rt:
        caps = {"hbm": 4096, "host": rt.page_store.cache.capacity_bytes, "ssd": 4096}
        c = StateCoordinator(caps, [TenantQuota("a", tuple(caps.items()))],
                             CostProfile("lane", (1,) * 8), quantum=1024,
                             max_cost=1024, pinned_bytes=pinned)
        rt.configure_backing_tenants({"a": {"host": caps["host"], "ssd": 4096}},
                                     authority=c.physical)
        residency = ResidencyAuthority(rt, c)
        rt.device_residency.configure_residency_authority(residency)
        a = rt.create_matrix(desc, data, tenant_id="a")

        class Policy:
            def validate_output(self, descriptor):
                assert descriptor == desc

            def read_regions(self, output):
                return (ReadRegion(0, output),)

            def workspace_bytes(self, output):
                return 0

        def kernel(inputs, output, workspace, tile, stream, transition):
            if cuda:
                torch.add(inputs.pages[0], 1, out=output)
            else:
                np.add(inputs.pages[0], 1, out=output)

        with a.begin_transaction() as ta:
            ta.reserve_update_pages(coords)
            work = (8, 32 if cuda else 0, 32 if cuda else 0,
                    0 if cuda else 64, 0, 32, 0, 0)
            op = Operation(
                Owner("a", "s0", "1", ta.transaction_id, rt.runtime_id,
                      "native-update", "state0", "r0"),
                "op0", ta.base_snapshot.manifest_id, native_scope(coords), work, 0,
            )
            group = c.choose_group((op,))
            assert group is not None and len(group.operations) == 1
            spec = UpdateSpec(desc, tuple(desc.page_valid_region(q) for q in coords))
            authority = NativeWindowAuthority(c, op, group=group, residency=residency,
                                              revalidate=lambda candidate, op=op: candidate == op)
            admission = UpdateAdmission(
                compile_snapshot_update(spec, ta.handle, ta.base_snapshot),
                Policy(), coordinates=coords,
            )
            report = stage_native_group(
                group, (NativeGroupUpdate(authority, ta, admission, kernel),),
            )
            assert report.pages == (2,)
            assert report.depth == 1
            assert ta.commit().committed
            np.testing.assert_array_equal(a.read(), data + 1)
            residency.flush()
            assert rt.device_pool.stats().allocated_bytes == 0


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("schedule", ["fifo", "vabp", "ve-vabp"])
def test_group_stages_two_real_transactions(device, fail, warm, schedule):
    cuda = device.startswith("cuda")
    if cuda:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
    pinned = 64 if cuda else 0
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=pinned, storage_bytes=4096)
    desc = MatrixDescriptor("float32", (8,), (4,), LayoutDescriptor("logical-c", (0,), 0))
    coords = ((0,), (1,))
    data = np.arange(8, dtype=np.float32)
    with Runtime.open(device=device, budget=budget) as rt:
        caps = {"hbm": 4096, "host": rt.page_store.cache.capacity_bytes, "ssd": 4096}
        c = StateCoordinator(caps, [TenantQuota("a", tuple(caps.items()))],
                             CostProfile("group", (1,) * 8), quantum=1024,
                             max_cost=1024, pinned_bytes=pinned)
        rt.configure_backing_tenants({"a": {"host": caps["host"], "ssd": 4096}},
                                     authority=c.physical)
        residency = ResidencyAuthority(rt, c)
        rt.device_residency.configure_residency_authority(residency)
        a = rt.create_matrix(desc, data, tenant_id="a")
        b = rt.create_matrix(desc, data + 10, tenant_id="a")
        rt.retain_backed_outputs = warm
        if warm:
            for handle in (a, b):
                with handle.snapshot() as snap:
                    version = handle._resolve_page_version((0,), snap)
                    rt.device_residency.prefetch(version)

        class Policy:
            def validate_output(self, descriptor):
                assert descriptor == desc
            def read_regions(self, output):
                return (ReadRegion(0, output),)
            def workspace_bytes(self, output):
                return 0

        calls = []
        def kernel(i):
            def run(inputs, output, workspace, tile, stream, transition):
                calls.append((i, tile.coordinate))
                assert c.physical.snapshot()["pinned"] == pinned
                if i == 1 and tile.coordinate == (0,):
                    assert sum(len([e for e in lane.service.events.values() if e[1] is None])
                               for lane in c._group._lanes.values()) == 2
                    if fail and not warm:
                        raise RuntimeError("group kernel injected failure")
                if fail and warm and i == 1 and tile.coordinate == (1,):
                    # First wave has already handed off two private candidates.
                    raise RuntimeError("group kernel injected failure")
                if cuda:
                    torch.add(inputs.pages[0], i + 1, out=output)
                else:
                    np.add(inputs.pages[0], i + 1, out=output)
            return run

        with a.begin_transaction() as ta, b.begin_transaction() as tb:
            for tx in (ta, tb):
                tx.reserve_update_pages(coords)
            work = (8, 32 if cuda else 0, 32 if cuda else 0,
                    0 if cuda else 64, 0, 32, 0, 0)
            ops = tuple(Operation(
                Owner("a", f"s{i}", "1", tx.transaction_id, rt.runtime_id,
                      "native-update", f"state{i}", f"r{i}"),
                f"op{i}", tx.base_snapshot.manifest_id, native_scope(coords), work, i,
            ) for i, tx in enumerate((ta, tb)))
            group = c.choose_group(ops)
            updates = []
            spec = UpdateSpec(desc, tuple(desc.page_valid_region(q) for q in coords))
            for i, (op, tx) in enumerate(zip(ops, (ta, tb), strict=True)):
                authority = NativeWindowAuthority(c, op, group=group, residency=residency,
                                                  retain_output=warm,
                                                  revalidate=lambda candidate, op=op: candidate == op)
                admission = UpdateAdmission(compile_snapshot_update(spec, tx.handle, tx.base_snapshot),
                                            Policy(), coordinates=coords)
                updates.append(NativeGroupUpdate(authority, tx, admission, kernel(i)))
            if fail:
                with pytest.raises(RuntimeError, match="group kernel injected failure"):
                    stage_native_group(group, updates, schedule=schedule)
                assert c.snapshot()["frozen"]
                assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] > 0
                assert c.physical.snapshot()["pools"]["host"]["quarantine"] == pinned
                ta.rollback()
                tb.rollback()
                np.testing.assert_array_equal(a.read(), data)
                np.testing.assert_array_equal(b.read(), data + 10)
            else:
                report = stage_native_group(group, updates, schedule=schedule)
                assert report.pages == (2, 2) and report.max_pending == 2
                assert report.async_dma == cuda
                assert report.schedule == schedule
                assert report.fallback_reason is None
                expected_transfer = 16 if warm else 32
                assert report.estimated_transfer_bytes == (expected_transfer, expected_transfer)
                assert report.actual_transfer_bytes == (expected_transfer, expected_transfer)
                assert report.scheduler_seconds >= 0
                assert report.ready_window == 8
                actual = list(work)
                if warm:
                    actual[1 if cuda else 3] -= 16
                assert all(receipt.work == tuple(actual) for receipt in report.receipts)
                assert report.resident_hits == ((1, 1) if warm else (0, 0))
                assert report.retained_outputs == ((2, 2) if warm else (0, 0))
                identities = {(key.transaction_id, key.coordinate): (record.key, record.claim)
                              for key, record in residency._candidates.items()}
                assert len(identities) == (4 if warm else 0)
                assert c.snapshot()["state"] == "idle"
                assert c.physical.snapshot()["pinned"] == 0
                np.testing.assert_array_equal(a.read(), data)
                np.testing.assert_array_equal(b.read(), data + 10)
                ta_id, tb_id = ta.transaction_id, tb.transaction_id
                assert ta.commit().committed
                np.testing.assert_array_equal(a.read(), data + 1)
                np.testing.assert_array_equal(b.read(), data + 10)
                assert all(key.transaction_id == tb_id for key in residency._candidates)
                assert tb.commit().committed
                np.testing.assert_array_equal(b.read(), data + 12)
                if warm:
                    for handle, txid in ((a, ta_id), (b, tb_id)):
                        with handle.snapshot() as snap:
                            for coordinate in coords:
                                version = handle._resolve_page_version(coordinate, snap)
                                record = residency._resident[version.page_version_id]
                                assert (record.key, record.claim) == identities[(txid, coordinate)]
                residency.assert_tracked()
            if not fail:
                residency.flush()
                assert rt.device_pool.stats().allocated_bytes == 0
            else:
                # Quarantined input residents remain physically owned until
                # runtime shutdown; the failed output candidates must not leak.
                assert not residency._outputs and not residency._candidates
                assert rt.device_pool.stats().allocated_bytes == (32 if warm else 0)


def test_completed_lane_settles_while_peer_lane_is_still_executing():
    """A short lane retires its grant before the longer peer finishes."""
    budget = ResourceBudget(
        device_bytes=8192, host_payload_bytes=32768, pinned_bytes=0, storage_bytes=8192,
    )
    desc = MatrixDescriptor("float32", (12,), (4,), LayoutDescriptor("logical-c", (0,), 0))
    coords_a, coords_b = ((0,),), ((0,), (1,), (2,))
    data = np.arange(12, dtype=np.float32)

    with Runtime.open(device="cpu", budget=budget) as rt:
        caps = {"hbm": 8192, "host": rt.page_store.cache.capacity_bytes, "ssd": 8192}
        c = StateCoordinator(
            caps, [TenantQuota("a", tuple(caps.items()))],
            CostProfile("lane-drain", (1,) * 8), quantum=1024,
            max_cost=4096, pinned_bytes=0,
        )
        rt.configure_backing_tenants(
            {"a": {"host": caps["host"], "ssd": 8192}}, authority=c.physical,
        )
        residency = ResidencyAuthority(rt, c)
        rt.device_residency.configure_residency_authority(residency)
        a = rt.create_matrix(desc, data, tenant_id="a")
        b = rt.create_matrix(desc, data + 20, tenant_id="a")

        class Policy:
            def validate_output(self, descriptor):
                assert descriptor == desc
            def read_regions(self, output):
                return (ReadRegion(0, output),)
            def workspace_bytes(self, output):
                return 0

        def make_update(handle, coordinates, index):
            tx = handle.begin_transaction()
            tx.reserve_update_pages(coordinates)
            work = (12, 0, 0, 48, 0, 48, 0, 0)
            op = Operation(
                Owner("a", f"lane{index}", "1", tx.transaction_id, rt.runtime_id,
                      "native-update", f"state{index}", f"r{index}"),
                f"op{index}", tx.base_snapshot.manifest_id,
                native_scope(coordinates), work, index,
            )
            authority = NativeWindowAuthority(
                c, op, group=group, residency=residency,
                revalidate=lambda candidate, op=op: candidate == op,
            )
            spec = UpdateSpec(
                desc, tuple(desc.page_valid_region(q) for q in coordinates),
            )
            admission = UpdateAdmission(
                compile_snapshot_update(spec, tx.handle, tx.base_snapshot),
                Policy(), coordinates=coordinates,
            )
            return tx, op, authority, admission

        # Create transactions and operations before selecting the joint group.
        ta = a.begin_transaction()
        tb = b.begin_transaction()
        ta.reserve_update_pages(coords_a)
        tb.reserve_update_pages(coords_b)
        work = (12, 0, 0, 48, 0, 48, 0, 0)
        opa = Operation(
            Owner("a", "lane0", "1", ta.transaction_id, rt.runtime_id,
                  "native-update", "state0", "r0"),
            "op0", ta.base_snapshot.manifest_id, native_scope(coords_a), work, 0,
        )
        opb = Operation(
            Owner("a", "lane1", "1", tb.transaction_id, rt.runtime_id,
                  "native-update", "state1", "r1"),
            "op1", tb.base_snapshot.manifest_id, native_scope(coords_b), work, 1,
        )
        group = c.choose_group((opa, opb))
        assert group is not None

        def authority_and_admission(tx, op, coordinates):
            authority = NativeWindowAuthority(
                c, op, group=group, residency=residency,
                revalidate=lambda candidate, op=op: candidate == op,
            )
            spec = UpdateSpec(desc, tuple(desc.page_valid_region(q) for q in coordinates))
            admission = UpdateAdmission(
                compile_snapshot_update(spec, tx.handle, tx.base_snapshot),
                Policy(), coordinates=coordinates,
            )
            return authority, admission

        auth_a, admission_a = authority_and_admission(ta, opa, coords_a)
        auth_b, admission_b = authority_and_admission(tb, opb, coords_b)
        observed = []

        def kernel_a(inputs, output, workspace, tile, stream, transition):
            np.add(inputs.pages[0], 1, out=output)

        def kernel_b(inputs, output, workspace, tile, stream, transition):
            if tile.coordinate == (2,):
                observed.append((auth_a._done, tuple(group._lanes), c._group is group))
            np.add(inputs.pages[0], 2, out=output)

        report = stage_native_group(
            group,
            (
                NativeGroupUpdate(auth_a, ta, admission_a, kernel_a),
                NativeGroupUpdate(auth_b, tb, admission_b, kernel_b),
            ),
            schedule="fifo",
        )
        assert observed == [(True, (opb,), True)]
        assert report.pages == (1, 3)
        assert ta.commit().committed
        assert tb.commit().committed
        np.testing.assert_array_equal(a.read(), data + np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        np.testing.assert_array_equal(b.read(), data + 22)
        residency.flush()
        assert c.snapshot()["state"] == "idle"
        assert rt.device_pool.stats().allocated_bytes == 0
