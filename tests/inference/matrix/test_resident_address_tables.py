"""Pool metadata reuse preserves current pins, candidate isolation and padding."""

import unittest

import torch

from memt_stack.inference.runtime.matrix.execution import (
    MatrixBatchBindings,
    MatrixBindings,
    MatrixRuntime,
)
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from tests.inference.matrix.adapters import DynamicMatrixAdapter


class ResidentAddressTests(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        self.pages = PageManager(
            {(2, 2): 8, (3, 3): 2}, max_bytes=5000, device=self.device
        )
        self.refs = [self.pages.allocate((2, 2)) for _ in range(5)]

    def tearDown(self):
        for ref in self.refs:
            self.pages.release(ref)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def addresses(self, refs, *, out=None):
        with self.pages.pinned_addresses(refs):
            result = self.pages.address_tensor(refs, out=out)
            expected = [self.pages._view(ref).data_ptr() for ref in refs]
            self.assertEqual(result.tolist(), expected)
            self.assertTrue(result.is_contiguous())
            return result

    def test_contiguous_pages_borrow_existing_metadata_storage(self):
        table = self.addresses(self.refs[:3])
        pool = self.pages.pools[(2, 2)]
        self.assertEqual(
            table.untyped_storage().data_ptr(),
            pool.addresses.untyped_storage().data_ptr(),
        )

    def test_irregular_and_duplicate_addresses_preserve_order(self):
        self.addresses([self.refs[i] for i in (3, 0, 3, 2)])

    def test_strided_pages_and_reverse_order(self):
        self.addresses(self.refs[::2])
        self.addresses(self.refs[::-1])

    def test_different_geometry_pools_and_preallocated_output(self):
        ref = self.pages.allocate((3, 3))
        self.refs.append(ref)
        refs = [self.refs[0], ref, self.refs[1]]
        out = torch.empty(3, dtype=torch.int64, device=self.pages.device)
        self.assertIs(self.addresses(refs, out=out), out)

    def test_released_refs_are_rejected_even_when_slot_can_be_reused(self):
        while self.pages.pools[(2, 2)].slots.free_slots:
            self.refs.append(self.pages.allocate((2, 2)))
        old = self.refs.pop()
        physical = self.pages.lease(old).physical
        self.pages.release(old)
        new = self.pages.allocate((2, 2))
        self.refs.append(new)
        replacement = self.pages.lease(new).physical
        self.assertEqual(replacement.slot_id, physical.slot_id)
        self.assertNotEqual(replacement.generation, physical.generation)
        self.addresses([new])
        with self.assertRaises((ValueError, KeyError)):
            self.pages.address_tensor([old])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ResidentAddressCudaTests(ResidentAddressTests):
    device = "cuda"


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class BatchAddressCudaTests(unittest.TestCase):
    def setUp(self):
        self.pages = PageManager({(2, 2): 24}, max_bytes=8000, device="cuda")
        self.runtime = MatrixRuntime(self.pages)
        self.segments = self.runtime.segments
        self.adapter = DynamicMatrixAdapter((4, 4))
        self.segments.create("x", self.adapter.contract, {"matrix": torch.ones(4, 4)})
        self.segments.create(
            "y", self.adapter.contract, {"matrix": torch.full((4, 4), 2.0)}
        )
        self.keys = [key for key, _ in self.adapter.contract.matrices[0].tiles()]

    def tearDown(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def gather(self, table):
        from memt_stack.inference.models.common.page_access import gather_pages

        return gather_pages(table, 2, 2, dtype=torch.float32)

    def test_batched_current_pointers_and_padding_gather_exact_values(self):
        with self.segments.snapshot("x") as x, self.segments.snapshot("y") as y:
            readers = [
                MatrixBindings(self.segments, snap, AccessPlan()) for snap in (x, y)
            ]
            try:
                table = MatrixBatchBindings(
                    [readers[0], None, readers[1]]
                ).read_page_table(self.keys, "cuda")
                result = self.gather(table)
                torch.testing.assert_close(
                    result.cpu(),
                    torch.tensor([1.0, 0.0, 2.0])[:, None, None, None].expand(
                        3, 4, 2, 2
                    ),
                    rtol=0,
                    atol=0,
                )
            finally:
                for reader in readers:
                    reader.close()

    def test_publish_and_rollback_keep_old_and_new_roots_distinct(self):
        full = self.adapter.contract.matrices[0].region
        with self.segments.snapshot("x") as old:
            original = MatrixBindings(self.segments, old, AccessPlan())
            try:
                old_table = original.read_page_table(self.keys, "cuda")
                for publish, fill in [(False, 9.0), (True, 3.0)]:
                    with self.runtime.transactions.begin(
                        "x", UpdatePlan((full,))
                    ) as tx:
                        writer = MatrixBindings(
                            self.segments, tx.base, AccessPlan(writes=(full,)), tx
                        )
                        try:
                            table = MatrixBatchBindings(
                                [original], [writer]
                            ).write_page_table(self.keys, "cuda")
                            for key in self.keys:
                                self.pages._view(tx.owned[key]).fill_(fill)
                            torch.testing.assert_close(
                                self.gather(table),
                                torch.full((1, 4, 2, 2), fill, device="cuda"),
                                rtol=0,
                                atol=0,
                            )
                        finally:
                            writer.close()
                        if publish:
                            tx.mark_written(full)
                            tx.commit()
                    with self.segments.snapshot("x") as current:
                        reader = MatrixBindings(self.segments, current, AccessPlan())
                        try:
                            expected = fill if publish else 1.0
                            torch.testing.assert_close(
                                self.gather(reader.read_page_table(self.keys, "cuda")),
                                torch.full((4, 2, 2), expected, device="cuda"),
                                rtol=0,
                                atol=0,
                            )
                        finally:
                            reader.close()
                    torch.testing.assert_close(
                        self.gather(old_table),
                        torch.ones((4, 2, 2), device="cuda"),
                        rtol=0,
                        atol=0,
                    )
            finally:
                original.close()

    def test_deferred_completion_keeps_borrowed_address_pages_pinned(self):
        class Completion:
            done = False

            def query(self):
                return self.done

        event = Completion()
        with self.segments.snapshot("x") as snapshot:
            binding = MatrixBindings(
                self.segments, snapshot, AccessPlan(), completion=event
            )
            table = binding.read_page_table(self.keys, "cuda")
            self.segments.drop("x")
            binding.close()
        self.assertEqual(len(self.pages._pending), 1)
        torch.testing.assert_close(
            self.gather(table), torch.ones((4, 2, 2), device="cuda"), rtol=0, atol=0
        )
        torch.cuda.synchronize()
        event.done = True
        self.pages.poll()
        self.assertEqual(len(self.pages._pending), 0)
