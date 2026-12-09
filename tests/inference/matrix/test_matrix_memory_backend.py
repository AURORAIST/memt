"""R1c contract tests using a real GMMR CPU runtime, not a fake store."""

import unittest

import torch

try:
    import memt_stack.matrix_memory as gmmr
except ModuleNotFoundError as error:
    if error.name != "memt_stack.matrix_memory":
        raise
    gmmr = None

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region
from memt_stack.inference.runtime.matrix.matrix_memory_backend import GMMRMemoryStatePool
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.state.registry import StateRegistry


@unittest.skipIf(gmmr is None, "GMMR optional dependency not installed")
class GMMRBackendTests(unittest.TestCase):
    def setUp(self):
        self.runtime = gmmr.Runtime.open(device="cpu")
        self.addCleanup(self.runtime.close)
        self.contract = MemoryContract(
            (
                MatrixDescriptor("a", (2, 3), (2, 3)),
                MatrixDescriptor("b", (2, 2), (2, 2)),
            ),
            CompatibilityDescriptor("test", "fp32", "reference"),
        )
        self.pool = GMMRMemoryStatePool(
            self.runtime, self.contract, {0: ("a",), 1: ("b",)}, page_bytes=16
        )
        self.a, self.b = (d.region for d in self.contract.matrices)
        self.addCleanup(self.drop_all)

    def drop_all(self):
        for key in self.pool.object_ids:
            self.pool.drop(key)
        self.pool.collect()

    def create(self, key, *, value=None):
        self.pool.create(key)
        if value is not None:
            self.pool.write(key, 0, value.reshape(1, 1, 2, 3))
        self.pool.set_version(key, 0)

    def read(self, key, region):
        with self.pool.step(AccessPlan((region,))) as step:
            step.add_reader(key)
            return step.bindings((key,)).readers[0].read(region)

    def test_real_slot_and_noncontiguous_region(self):
        values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        self.create(0, value=values)
        self.assertEqual(self.runtime.stats().object_count, 1)
        partial = Region("a", 0, 2, 1, 3)
        torch.testing.assert_close(self.read(0, partial), values[:, 1:])
        self.pool.drop(0)
        self.assertEqual(self.runtime.stats().object_count, 0)

    def test_old_snapshot_and_partial_cross_slot_update(self):
        values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        self.create(0, value=values)
        self.pool.write(0, 1, torch.full((1, 1, 2, 2), 9.0))
        self.pool.set_version(0, 1)
        self.create(1)
        part = Region("a", 0, 2, 1, 3)
        with self.pool.step(AccessPlan((self.a, self.b), (part,))) as step:
            step.add_writer(0, 1, UpdatePlan((part,)))
            binding = step.bindings((0,), (1,))
            binding.writers[0].write(part, torch.full((2, 2), 7.0))
            step.commit()
            self.pool.set_version(1, 2)
        expected = values.clone()
        expected[:, 1:] = 7
        torch.testing.assert_close(self.read(1, self.a), expected)
        torch.testing.assert_close(self.read(1, self.b), torch.full((2, 2), 9.0))
        torch.testing.assert_close(self.read(0, self.a), values)

    def test_snapshot_survives_same_slot_publication(self):
        self.create(0)
        with self.pool.step(AccessPlan((self.a,))) as old:
            old.add_reader(0)
            reader = old.bindings((0,)).readers[0]
            with self.pool.step(AccessPlan((self.a,), (self.a,))) as step:
                step.add_writer(0, 0, UpdatePlan((self.a,)))
                step.bindings((0,), (0,)).writers[0].write(
                    self.a, torch.ones(2, 3)
                )
                step.commit()
                self.pool.set_version(0, 1)
            torch.testing.assert_close(reader.read(self.a), torch.zeros(2, 3))
            torch.testing.assert_close(self.read(0, self.a), torch.ones(2, 3))
            with self.assertRaisesRegex(RuntimeError, "active readers"):
                self.pool.drop(0)

    def test_abort_and_incomplete_candidate(self):
        self.create(0)
        self.create(1)
        with self.pool.step(AccessPlan((self.a,), (self.a, self.b))) as step:
            step.add_writer(0, 1, UpdatePlan((self.a, self.b)))
            writer = step.bindings((0,), (1,)).writers[0]
            writer.write(self.a, torch.ones(2, 3))
            with self.assertRaisesRegex(RuntimeError, "uncommitted"):
                self.pool.set_version(1, 1)
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                step.commit()
        torch.testing.assert_close(self.read(1, self.a), torch.zeros(2, 3))
        self.assertEqual(self.runtime.stats().active_snapshot_count, 0)

    def test_registry_uses_real_backend_for_clone_and_atomic_reset(self):
        pool = PagedStatePool(
            {0: (1, 1, 2, 3), 1: (1, 1, 2, 2)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cpu",
            external_storage=True,
        )
        pool.install_external_backend(self.pool)
        registry = StateRegistry(pool)
        source = registry.create_empty()
        record = registry.resolve(source)
        op = registry.begin_write(source)
        pool.write_layer(record.external_slot.slot_id, 0, torch.ones(1, 1, 2, 3))
        registry.mark_commit_applied(source, operation=op)
        clone = registry.clone(source)
        copy = registry.resolve(clone)
        torch.testing.assert_close(
            self.read(copy.external_slot.slot_id, self.a), torch.ones(2, 3)
        )
        with self.pool._slot(copy.external_slot.slot_id).handle.snapshot() as snap:
            generation = snap.generation
        registry.reset(clone)
        with self.pool._slot(copy.external_slot.slot_id).handle.snapshot() as snap:
            self.assertEqual(snap.generation, generation + 1)
        torch.testing.assert_close(
            self.read(copy.external_slot.slot_id, self.a), torch.zeros(2, 3)
        )
        registry.release(clone)
        registry.release(source)
        self.assertEqual(pool.nbytes, 0)
        self.assertEqual(self.runtime.stats().object_count, 0)


if __name__ == "__main__":
    unittest.main()
