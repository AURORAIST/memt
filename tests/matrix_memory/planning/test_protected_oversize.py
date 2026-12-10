"""U1-F: same bounded-window acceptance at CPU scale and opt-in CUDA scale."""

import os

import numpy as np
import pytest

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.adapters.contract import (
    NumericalPolicy,
    OperatorDescriptor,
    ResourceProfile,
)
from memt_stack.matrix_memory.adapters.update import UpdateExecutionOptions
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update.update_compiler import UpdateSpec


@pytest.mark.parametrize(
    "device,side,page,pool_bytes",
    [
        ("cpu", 1024, 256, 1 << 20),
        ("cuda:0", 32768, 2048, 1 << 30),
    ],
)
def test_protected_oversize_update(device, side, page, pool_bytes):
    cuda = device.startswith("cuda")
    if cuda:
        if os.environ.get("GMMR_U1F_LARGE_CUDA") != "1":
            pytest.skip("opt-in 4 GiB CUDA acceptance; set GMMR_U1F_LARGE_CUDA=1")
        torch = pytest.importorskip("torch")
        assert torch.cuda.is_available(), "explicit CUDA acceptance requires a real GPU"
    else:
        torch = None
    desc = MatrixDescriptor(
        "float32", (side, side), (page, page), LayoutDescriptor("logical-c", (0, 1), 0)
    )
    nbytes = side * side * 4
    page_bytes = page * page * 4
    budget = ResourceBudget(
        device_bytes=pool_bytes,
        host_payload_bytes=32 * page_bytes,
        pinned_bytes=8 * page_bytes if cuda else 0,
        storage_bytes=3 * nbytes,
        cached_metadata_entries=16384,
    )
    coords = tuple(np.ndindex(desc.page_grid))
    regions = tuple(desc.page_valid_region(q) for q in coords)

    def value(region):
        return region.starts[0] // page * desc.page_grid[1] + region.starts[1] // page

    class Policy:
        def validate_output(self, descriptor):
            assert descriptor == desc

        def read_regions(self, output):
            return (ReadRegion(0, output),)

        def workspace_bytes(self, output):
            return 0

    class Operation:
        policy = Policy()

        def __init__(self, fail_at=None):
            self.fail_at = fail_at
            self.calls = 0

        def describe_update(self, base, sources):
            return UpdateSpec(base, regions)

        def kernel(self, inputs, output, workspace, tile, stream, transition):
            self.calls += 1
            if cuda:
                torch.add(inputs.pages[0], 1, out=output)
            else:
                np.add(inputs.pages[0], 1, out=output)
            if self.calls == self.fail_at:
                raise RuntimeError("oversize injected tile failure")

    def op(fail_at=None):
        return OperatorDescriptor(
            "oversize-protected",
            "update",
            1,
            lambda: Operation(fail_at),
            Policy(),
            NumericalPolicy(),
            ResourceProfile(lambda shape: 0, nbytes),
        )

    # Chunked creation and Page-wise independent verification: never construct
    # the full 4 GiB matrix in Host RAM.
    with Runtime.open(device=device, budget=budget) as rt:
        h = rt.create_matrix(
            desc, chunks=((r, np.full(r.shape, value(r), np.float32)) for r in regions)
        )
        opts = UpdateExecutionOptions(protected_window=True, pipeline_depth=2, schedule="ve-vabp")
        with h.snapshot() as old:
            with pytest.raises(RuntimeError, match="oversize injected tile failure"):
                rt.execute_update(h, op(2), options=opts)
            assert rt.disk_store.used_bytes == nbytes
            assert rt.device_pool.stats().allocated_bytes == 0
            assert rt.disk_store.reserved_payload_bytes == rt._planning_metadata_entries == 0
            before = rt.device_pool.stats().total_allocations
            result = rt.execute_update(h, op(), options=opts)
            assert result.execution.tile_count == len(regions)
            assert result.execution.depth == 2
            assert result.commit.committed and not result.commit.cleanup_errors
            assert rt.device_pool.stats().total_allocations - before == 2
            assert rt.device_pool.stats().allocated_bytes == 0
            assert rt.disk_store.reserved_payload_bytes == rt._planning_metadata_entries == 0
            for region in regions:
                np.testing.assert_array_equal(
                    h.read(region), np.full(region.shape, value(region) + 1, np.float32)
                )
                np.testing.assert_array_equal(
                    h.read(region, snapshot=old), np.full(region.shape, value(region), np.float32)
                )
            assert rt.disk_store.used_bytes == 2 * nbytes
        rt.collect_garbage()
        assert rt.disk_store.used_bytes == nbytes
