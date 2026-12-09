import numpy as np
import pytest

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime, StorageConfig
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update_admission import UpdateAdmission
from memt_stack.matrix_memory.planning.update_compiler import UpdateSpec, compile_snapshot_update
from memt_stack.matrix_memory.planning.update_executor import stage_update


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def test_partial_update_stages_only_changed_pages():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(8, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, sparse=((3,),)), h, old)
            admission = UpdateAdmission(p, Policy())
            called = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                called.append(tile.coordinate)
                output[:] = inputs.pages[0]
                output[1] = 99

            assert stage_update(tx, admission, kernel).tile_count == 1
            assert called == [(1,)]
            np.testing.assert_array_equal(h.read(), original)
            tx.commit()
            expected = original.copy()
            expected[3] = 99
            np.testing.assert_array_equal(h.read(), expected)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


def test_failure_after_first_page_forces_rollback():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(8, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, sparse=((1,), (3,))), h, old)

            def kernel(inputs, output, workspace, tile, stream, transition):
                if tile.coordinate == (1,):
                    raise ValueError("injected")
                output[:] = inputs.pages[0]
                output[1] = 99

            with pytest.raises(ValueError, match="injected"):
                stage_update(tx, UpdateAdmission(p, Policy()), kernel)
            with pytest.raises(RuntimeError, match="must roll back"):
                tx.commit()
        np.testing.assert_array_equal(h.read(), original)


class PreservePolicy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return ()

    def workspace_bytes(self, output):
        return 0


def preserve_kernel(inputs, output, workspace, tile, stream, transition):
    output.fill(99)
    for i, region in enumerate(transition.preserve):
        for relative, view in inputs.fragments_for(i):
            slices = tuple(slice(a + s - base, b + s - base)
                           for a, b, s, base in zip(relative.starts, relative.stops,
                                                    region.starts, tile.output.starts))
            output[slices] = view


@pytest.mark.parametrize("shape,page,epoch", [((10,), (2,), 0),
                                             ((7,), (2,), 0),
                                             ((8,), (4,), 1),
                                             ((0,), (2,), 0),
                                             ((9,), (2,), 0)])
def test_geometry_update_preserves_old_snapshot(shape, page, epoch):
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    target = MatrixDescriptor("float32", shape, page, LayoutDescriptor("c", (0,), epoch))
    original = np.arange(8, dtype=np.float32)
    expected = np.full(shape, 99, dtype=np.float32)
    expected[:min(shape[0], 8)] = original[:min(shape[0], 8)]
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(target, fill_new=True), h, old)
            stage_update(tx, UpdateAdmission(p, PreservePolicy()), preserve_kernel)
            assert h.descriptor() == d
            np.testing.assert_array_equal(h.read(), original)
            tx.commit()
            assert h.descriptor() == target
            np.testing.assert_array_equal(h.read(), expected)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


def test_relayout_failure_does_not_publish_new_descriptor():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    target = MatrixDescriptor("float32", (8,), (4,), LayoutDescriptor("c", (0,), 1))
    original = np.arange(8, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(target), h, old)

            def kernel(inputs, output, workspace, tile, stream, transition):
                if tile.coordinate == (1,):
                    raise ValueError("injected relayout failure")
                preserve_kernel(inputs, output, workspace, tile, stream, transition)

            with pytest.raises(ValueError, match="injected"):
                stage_update(tx, UpdateAdmission(p, PreservePolicy()), kernel)
            with pytest.raises(RuntimeError, match="must roll back"):
                tx.commit()
        assert h.descriptor() == d
        np.testing.assert_array_equal(h.read(), original)


@pytest.mark.parametrize("shape,page,epoch", [((10,), (2,), 0),
                                             ((7,), (2,), 0),
                                             ((8,), (4,), 1)])
@pytest.mark.parametrize("fault", [None, "before_journal_write", "after_journal_fsync"])
def test_durable_geometry_update_replay(tmp_path, shape, page, epoch, fault):
    base = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    target = MatrixDescriptor("float32", shape, page, LayoutDescriptor("c", (0,), epoch))
    original = np.arange(8, dtype=np.float32)
    expected = np.full(shape, 99, dtype=np.float32)
    expected[:min(shape[0], 8)] = original[:min(shape[0], 8)]
    armed = [False]

    def inject(point):
        if armed[0] and point == fault:
            armed[0] = False
            raise RuntimeError("injected geometry journal fault")

    storage = StorageConfig(directory=tmp_path / "store", durable=True,
                            fsync=False, fault_hook=inject)
    budget = ResourceBudget(device_bytes=128)
    with Runtime.open(device="cpu", budget=budget, storage=storage) as rt:
        h = rt.create_matrix(base, original)
        object_id = h.object_id
        with h.snapshot() as old, h.begin_transaction() as tx:
            plan = compile_snapshot_update(UpdateSpec(target, fill_new=True), h, old)
            stage_update(tx, UpdateAdmission(plan, PreservePolicy()), preserve_kernel)
            if fault is None:
                assert tx.commit().committed
            else:
                armed[0] = True
                with pytest.raises(RuntimeError, match="injected geometry"):
                    tx.commit()
            np.testing.assert_array_equal(h.read(snapshot=old), original)
        assert rt.snapshot_manager.active_count == 0
        rt._durability.crashed = True

    with Runtime.open(device="cpu", budget=budget, storage=storage) as recovered:
        h = recovered.open_matrix(object_id)
        committed = fault != "before_journal_write"
        assert h.descriptor() == (target if committed else base)
        np.testing.assert_array_equal(h.read(), expected if committed else original)
