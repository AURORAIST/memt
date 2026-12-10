import numpy as np
import pytest

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    ResourceBudget,
    Runtime,
    StorageConfig,
)
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update.update_admission import UpdateAdmission
from memt_stack.matrix_memory.planning.update.update_compiler import (
    UpdateSpec,
    compile_snapshot_update,
)
from memt_stack.matrix_memory.planning.update.update_executor import stage_update


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


@pytest.mark.parametrize("schedule", ["fifo", "vabp", "ve-vabp"])
def test_pipeline_changed_pages(schedule):
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, (Region((2,), (6,)),)), h, old)
            order = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            report = stage_update(
                tx, UpdateAdmission(p, Policy()), kernel, pipeline_depth=2, schedule=schedule
            )
            assert report.depth == 2
            assert report.tile_count == 2
            assert sorted(order) == [(1,), (2,)]
            np.testing.assert_array_equal(h.read(), original)
            tx.commit()
            expected = original.copy()
            expected[2:6] += 1
            np.testing.assert_array_equal(h.read(), expected)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


def test_pipeline_failure_poison():
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)

            def kernel(inputs, output, workspace, tile, stream, transition):
                if tile.coordinate == (2,):
                    raise ValueError("injected")
                np.add(inputs.pages[0], 1, out=output)

            with pytest.raises(ValueError, match="injected"):
                stage_update(tx, UpdateAdmission(p, Policy()), kernel, pipeline_depth=2)
            with pytest.raises(RuntimeError, match="must roll back"):
                tx.commit()
        np.testing.assert_array_equal(h.read(), original)


def test_evolution_pipeline_discovers_warm_tail():
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            with h.lease_device_page((7,), snapshot=old):
                pass
            p = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            order = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            report = stage_update(
                tx,
                UpdateAdmission(p, Policy()),
                kernel,
                pipeline_depth=2,
                schedule="ve-vabp",
                ready_window=2,
            )
            assert report.tile_count == 8
            assert order[0] == (7,)
            assert sorted(order) == [(i,) for i in range(8)]
            tx.commit()
            np.testing.assert_array_equal(h.read(), original + 1)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


@pytest.mark.parametrize("schedule", ["fifo", "vabp", "ve-vabp"])
@pytest.mark.parametrize("fault", [None, "kernel", "before_journal_write", "after_journal_fsync"])
def test_durable_update_pipeline_candidate_lifecycle(tmp_path, schedule, fault):
    """CPU backend integration: R5 durability, R6 update, R7 ownership."""
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    expected = original.copy()
    expected[2:10] += 1
    armed = [False]

    def inject(point):
        if armed[0] and point == fault:
            armed[0] = False
            raise RuntimeError("injected journal fault")

    storage = StorageConfig(
        directory=tmp_path / "store", durable=True, fsync=False, fault_hook=inject
    )
    budget = ResourceBudget(device_bytes=256)
    with Runtime.open(device="cpu", budget=budget, storage=storage) as rt:
        rt.retain_backed_outputs = True
        h = rt.create_matrix(d, original)
        object_id = h.object_id
        with h.snapshot() as old, h.begin_transaction() as tx:
            plan = compile_snapshot_update(UpdateSpec(d, (Region((2,), (10,)),)), h, old)
            calls = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                calls.append(tile.coordinate)
                if fault == "kernel" and len(calls) == 3:
                    raise RuntimeError("injected kernel fault")
                np.add(inputs.pages[0], 1, out=output)

            if fault == "kernel":
                with pytest.raises(RuntimeError, match="injected kernel"):
                    stage_update(
                        tx,
                        UpdateAdmission(plan, Policy()),
                        kernel,
                        pipeline_depth=2,
                        schedule=schedule,
                    )
                tx.rollback()
            else:
                report = stage_update(
                    tx, UpdateAdmission(plan, Policy()), kernel, pipeline_depth=2, schedule=schedule
                )
                assert report.tile_count == 4
                assert sorted(calls) == [(1,), (2,), (3,), (4,)]
                assert rt.device_residency.stats().retained_candidate_count == 4
                if fault is None:
                    receipt = tx.commit()
                    assert receipt.committed
                    assert not receipt.cleanup_errors
                    assert rt.device_residency.stats().adopted_candidate_count == 4
                    np.testing.assert_array_equal(h.read(), expected)
                else:
                    armed[0] = True
                    with pytest.raises(RuntimeError, match="injected journal"):
                        tx.commit()
            np.testing.assert_array_equal(h.read(snapshot=old), original)
        assert rt.device_residency.stats().retained_candidate_count == 0
        assert rt.device_residency.stats().candidate_cleanup_pending_count == 0
        assert rt.snapshot_manager.active_count == 0
        # Force replay rather than close-time checkpoint.
        rt._durability.crashed = True

    with Runtime.open(device="cpu", budget=budget, storage=storage) as recovered:
        restored = recovered.open_matrix(object_id)
        assert restored.descriptor() == d
        wanted = expected if fault in (None, "after_journal_fsync") else original
        np.testing.assert_array_equal(restored.read(), wanted)
        assert recovered.device_residency.stats().retained_candidate_count == 0
        assert recovered.recovery_report.replayed_records > 0


@pytest.mark.parametrize("schedule", ["fifo", "vabp", "ve-vabp"])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("fail", [False, True])
def test_update_pipeline_planning_lease_released(schedule, depth, fail):
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        baseline = rt._planning_metadata_entries
        with h.snapshot() as old, h.begin_transaction() as tx:
            bound = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)

            def kernel(inputs, output, workspace, tile, stream, transition):
                assert rt._planning_metadata_entries > baseline
                if fail and tile.coordinate == (2,):
                    raise ValueError("planning lease fault")
                np.add(inputs.pages[0], 1, out=output)

            if fail:
                with pytest.raises(ValueError, match="planning lease fault"):
                    stage_update(
                        tx,
                        UpdateAdmission(bound, Policy()),
                        kernel,
                        pipeline_depth=depth,
                        schedule=schedule,
                        ready_window=2,
                    )
                tx.rollback()
            else:
                stage_update(
                    tx,
                    UpdateAdmission(bound, Policy()),
                    kernel,
                    pipeline_depth=depth,
                    schedule=schedule,
                    ready_window=2,
                )
                tx.commit()
            assert rt._planning_metadata_entries == baseline
            np.testing.assert_array_equal(h.read(snapshot=old), original)
        np.testing.assert_array_equal(h.read(), original if fail else original + 1)


def test_ready_window_shrinks_without_losing_coordinate():
    from types import SimpleNamespace

    from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
    from memt_stack.matrix_memory.execution.ready_window import DeferredReadyWindow

    used = 0

    def reserve(n):
        nonlocal used
        if used + n > 5:
            return False
        used += n
        return True

    def release(n):
        nonlocal used
        used -= n
        assert used >= 0

    def retain(tile):
        if not reserve(4):
            raise ResourceBudgetExceeded("test window budget")

    def tile(q):
        return SimpleNamespace(coordinate=q)

    plan = SimpleNamespace(tile=tile)
    cursor = DeferredReadyWindow(
        plan,
        (tile((i,)) for i in range(5)),
        window=3,
        reserve=reserve,
        release=release,
        retain_tile=retain,
        release_tile=lambda _: release(4),
    )
    seen = []
    try:
        assert len(cursor.ready) == 1
        while cursor.ready:
            selected = cursor.pop_selected(cursor.ready[0].coordinate)
            seen.append(selected.coordinate)
            cursor.release_selected(selected)
            cursor.refill()
        assert seen == [(i,) for i in range(5)]
    finally:
        cursor.close()
    assert used == 0


def test_ready_window_close_releases_retry_coordinate():
    from types import SimpleNamespace

    from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
    from memt_stack.matrix_memory.execution.ready_window import DeferredReadyWindow

    used = 0

    def reserve(n):
        nonlocal used
        if used + n > 5:
            return False
        used += n
        return True

    def release(n):
        nonlocal used
        used -= n
        assert used >= 0

    def retain(tile):
        if not reserve(4):
            raise ResourceBudgetExceeded("test window budget")

    def tile(q):
        return SimpleNamespace(coordinate=q)

    cursor = DeferredReadyWindow(
        SimpleNamespace(tile=tile),
        (tile((i,)) for i in range(3)),
        window=3,
        reserve=reserve,
        release=release,
        retain_tile=retain,
        release_tile=lambda _: release(4),
    )
    assert used == 5
    cursor.close()
    cursor.close()
    assert used == 0
