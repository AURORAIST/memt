"""Exercise cached physical pointers with nonzero user data, independent of weights."""

import pytest
import torch

from memt_stack.inference.runtime.matrix.execution import (
    MatrixBatchBindings,
    MatrixBindings,
    MatrixRuntime,
)
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import AccessPlan
from tests.inference.matrix.adapters import DynamicMatrixAdapter


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cached_multiuser_pointers_gather_exact_values_and_zero_padding():
    from memt_stack.inference.models.common.page_access import gather_pages

    pages = PageManager({(2, 2): 12}, max_bytes=6000, device="cuda")
    runtime = MatrixRuntime(pages)
    adapter = DynamicMatrixAdapter((4, 4))
    keys = tuple(key for key, _ in adapter.contract.matrices[0].tiles())
    segments = runtime.segments
    try:
        segments.create("x", adapter.contract, {"matrix": torch.ones(4, 4)})
        segments.create("y", adapter.contract, {"matrix": torch.full((4, 4), 2.0)})
        with segments.snapshot("x") as x, segments.snapshot("y") as y:
            for _ in range(2):
                readers = [MatrixBindings(segments, s, AccessPlan()) for s in (x, y)]
                try:
                    table = MatrixBatchBindings([readers[0], None, readers[1]]).read_page_table(
                        keys, "cuda"
                    )
                    result = gather_pages(table, 2, 2, dtype=torch.float32)
                    expected = torch.tensor([1.0, 0.0, 2.0], device="cuda")
                    torch.testing.assert_close(
                        result,
                        expected[:, None, None, None].expand(3, 4, 2, 2),
                        rtol=0,
                        atol=0,
                    )
                finally:
                    for reader in readers:
                        reader.close()
        assert segments.page_resolutions.metrics()["hits"] == 2
    finally:
        for name in tuple(segments.active):
            segments.drop(name)
        segments.collect()
        assert not pages.records
