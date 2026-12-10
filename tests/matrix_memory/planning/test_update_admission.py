import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update.update_admission import UpdateAdmission
from memt_stack.matrix_memory.planning.update.update_compiler import (
    UpdateSpec,
    compile_snapshot_update,
)


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 4


def test_changed_page_admission_deduplicates_reads():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, np.arange(8, dtype=np.float32))
        with h.snapshot() as snap:
            bound = compile_snapshot_update(UpdateSpec(d, sparse=((3,),)), h, snap)
            admission = UpdateAdmission(bound, Policy())
            tiles = list(admission.iter_tiles())
            assert len(tiles) == 1
            tile = tiles[0]
            assert tile.coordinate == (1,)
            assert len(tile.input_pages) == 1
            assert tile.input_bytes == tile.output_bytes == 8
            assert tile.workspace_bytes == 4
            assert admission.preflight().tile_count == 1
            assert admission.obstruction(tile) is None
            external = rt.device_pool.allocate(64)
            try:
                assert admission.obstruction(tile) is not None
            finally:
                external.close()


def test_unchanged_plan_has_no_device_tiles():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, np.arange(8, dtype=np.float32))
        with h.snapshot() as snap:
            admission = UpdateAdmission(compile_snapshot_update(UpdateSpec(d), h, snap), Policy())
            assert admission.preflight().tile_count == 0
