"""Physical page-table bridge: a kernel consumes generic pages through the
shared Segment / Transaction managers, with the generic core as authority.

Covers read/write page tables, COW candidate pages, commit publication,
rollback, and pin lifetime on CPU; a real Triton gather kernel validates the
same bridge on CUDA.
"""

import unittest

import torch

from memt_stack.inference.runtime.matrix.execution import MatrixBindings, MatrixRuntime
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from tests.inference.matrix.adapters import DynamicMatrixAdapter


def _materialize(segments, segment, matrix_id="matrix"):
    descriptor = segment.descriptors[matrix_id]
    output = torch.empty(descriptor.shape)
    segments.read_into(segment, descriptor.region, output)
    return output


class PageTableBridgeTests(unittest.TestCase):
    def setUp(self):
        self.pages = PageManager({(2, 2): 8}, max_bytes=4000, scratch_bytes=512)
        self.runtime = MatrixRuntime(self.pages)
        self.segments = self.runtime.segments
        self.adapter = DynamicMatrixAdapter((4, 4))
        self.segments.create("x", self.adapter.contract, {"matrix": torch.zeros(4, 4)})
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def _keys(self, segment=None):
        descriptor = (segment or self.segments.active["x"]).descriptors["matrix"]
        return [key for key, _ in descriptor.tiles()]

    def test_read_page_table_maps_snapshot_pages_and_pins_them(self):
        keys = self._keys()
        with self.segments.snapshot("x") as snap:
            bindings = MatrixBindings(self.segments, snap, AccessPlan())
            table = bindings.read_page_table(keys, "cpu")
            for key, address in zip(keys, table.tolist()):
                self.assertEqual(
                    address, self.pages._view(snap.table.get(key)).data_ptr()
                )
            # An open pin keeps the physical page alive after the object is dropped.
            self.segments.drop("x")
            self.assertTrue(self.pages.records)
            bindings.close()
        self.pages.collect()

    def test_write_page_table_targets_candidate_pages_commit_publishes(self):
        descriptor = self.segments.active["x"].descriptors["matrix"]
        keys = self._keys()
        full = descriptor.region
        with self.segments.snapshot("x") as old:
            base = {k: self.pages._view(old.table.get(k)).data_ptr() for k in keys}
            with self.runtime.transactions.begin("x", UpdatePlan((full,))) as tx:
                bindings = MatrixBindings(
                    self.segments, old, AccessPlan(writes=(full,)), tx
                )
                table = bindings.write_page_table(keys, "cpu")
                for key, address in zip(keys, table.tolist()):
                    self.assertNotEqual(address, base[key])
                    self.assertEqual(
                        address, self.pages._view(tx.owned[key]).data_ptr()
                    )
                    # Simulate a kernel writing through the candidate pointers.
                    self.pages._view(tx.owned[key]).fill_(float(key.row + key.column))
                bindings.close()
                tx.mark_written(full)
                tx.commit()
            materialized = _materialize(self.segments, self.segments.active["x"])
            for key, tile in descriptor.tiles():
                block = materialized[
                    tile.row_start : tile.row_stop, tile.column_start : tile.column_stop
                ]
                torch.testing.assert_close(
                    block, torch.full_like(block, float(key.row + key.column))
                )
            torch.testing.assert_close(
                _materialize(self.segments, old), torch.zeros(4, 4)
            )

    def test_rollback_discards_candidate_pages_without_publishing(self):
        descriptor = self.segments.active["x"].descriptors["matrix"]
        keys = self._keys()
        full = descriptor.region
        before = len(self.pages.records)
        with self.runtime.transactions.begin("x", UpdatePlan((full,))) as tx:
            bindings = MatrixBindings(
                self.segments, self.segments.active["x"], AccessPlan(writes=(full,)), tx
            )
            bindings.write_page_table(keys, "cpu")
            for key in keys:
                self.pages._view(tx.owned[key]).fill_(5.0)
            bindings.close()
        self.assertEqual(len(self.pages.records), before)
        torch.testing.assert_close(
            _materialize(self.segments, self.segments.active["x"]), torch.zeros(4, 4)
        )
        self.assertFalse(self.segments.writers)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PageTableBridgeCudaTests(unittest.TestCase):
    def setUp(self):
        self.pages = PageManager(
            {(2, 2): 8}, max_bytes=4000, scratch_bytes=512, device="cuda"
        )
        self.runtime = MatrixRuntime(self.pages)
        self.segments = self.runtime.segments
        self.adapter = DynamicMatrixAdapter((4, 4))
        self.segments.create(
            "x",
            self.adapter.contract,
            {"matrix": torch.arange(16, dtype=torch.float32).view(4, 4).cuda()},
        )
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def _keys(self):
        descriptor = self.segments.active["x"].descriptors["matrix"]
        return [key for key, _ in descriptor.tiles()]

    def test_triton_gather_reads_generic_pages_and_commit_publishes(self):
        from memt_stack.inference.models.common.page_access import gather_pages

        keys = self._keys()
        with self.segments.snapshot("x") as snap:
            bindings = MatrixBindings(self.segments, snap, AccessPlan())
            table = bindings.read_page_table(keys, "cuda")
            gathered = gather_pages(table, 2, 2, dtype=torch.float32)  # [4, 2, 2]
            bindings.close()
        source = torch.arange(16, dtype=torch.float32).view(4, 4)
        descriptor = self.adapter.contract.matrices[0]
        for index, (key, tile) in enumerate(descriptor.tiles()):
            block = source[
                tile.row_start : tile.row_stop, tile.column_start : tile.column_stop
            ]
            torch.testing.assert_close(gathered[index].cpu(), block, rtol=0, atol=0)

        full = descriptor.region
        with self.segments.snapshot("x") as old:
            with self.runtime.transactions.begin("x", UpdatePlan((full,))) as tx:
                bindings = MatrixBindings(
                    self.segments, old, AccessPlan(writes=(full,)), tx
                )
                bindings.write_page_table(keys, "cuda")
                for key in keys:
                    self.pages._view(tx.owned[key]).fill_(
                        float(key.row * 10 + key.column)
                    )
                bindings.close()
                tx.mark_written(full)
                tx.commit()
            materialized = _materialize(self.segments, self.segments.active["x"])
            for key, tile in descriptor.tiles():
                block = materialized[
                    tile.row_start : tile.row_stop, tile.column_start : tile.column_stop
                ]
                torch.testing.assert_close(
                    block, torch.full_like(block, float(key.row * 10 + key.column))
                )
            torch.testing.assert_close(
                _materialize(self.segments, old).cpu(), source, rtol=0, atol=0
            )
        # The published tiles plus one recycled copy of the replaced tiles.
        self.assertEqual(self.pages.metrics()["pages_live"], 8)


if __name__ == "__main__":
    unittest.main()


def test_large_matrix_update_copies_only_radix_path_and_retains_one_page():
    from unittest.mock import patch

    from memt_stack.inference.runtime.matrix.descriptor import TileKey
    from memt_stack.inference.runtime.matrix.page_table import Node, PageTable, _route

    keys = [TileKey("large", 0, i // 128, i % 128) for i in range(16384)]
    table = PageTable().updated(dict.fromkeys(keys, "old"))

    def nodes(root):
        result, stack = set(), [root]
        while stack:
            current = stack.pop()
            result.add(current)
            stack.extend(
                child for child in current.children.values() if isinstance(child, Node)
            )
        return result

    before = nodes(table.root)
    updated = table.updated({keys[721]: "new"})
    fresh = nodes(updated.root) - before
    assert len(fresh) == len(_route(keys[721])) + 1
    assert table.get(keys[721]) == "old" and updated.get(keys[721]) == "new"
    assert len(list(updated.items())) == len(keys)
    # Reference accounting must also walk only fresh nodes, rather than scan
    # every unchanged tile when a new root is published.
    pages = PageManager({(1, 1): 1025}, max_bytes=1_000_000)
    from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
    from memt_stack.inference.runtime.matrix.contract import MemoryContract
    from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
    from memt_stack.inference.runtime.matrix.segments import SegmentManager

    segments = SegmentManager(pages)
    contract = MemoryContract(
        (MatrixDescriptor("large", (32, 32), (1, 1)),),
        CompatibilityDescriptor("m", "s", "f", (("w", "1"),)),
    )
    segments.create("x", contract)
    base = segments.active["x"]
    changed = next(iter(base.table.items()))[0]
    new = pages.allocate((1, 1))
    with segments.snapshot("x"):
        with patch.object(pages, "retain_many", wraps=pages.retain_many) as retain:
            segments.publish(
                "x", base, base.descriptors, base.table.updated({changed: new})
            )
        assert sum(len(call.args[0]) for call in retain.call_args_list) == 1
    pages.release(new)
    segments.drop("x")
    assert not pages.records and segments.index_nodes == 0
