import unittest

import torch

from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.invalidation import InvalidationCoordinator
from memt_stack.inference.runtime.matrix.ledger import Ledger
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger
from tests.inference.matrix.adapters import DynamicMatrixAdapter


class InvalidationResourceLedgerTests(unittest.TestCase):
    def setUp(self):
        self.audit_ledger = Ledger()
        self.pages = PageManager(
            {(2, 2): 64},
            max_bytes=100_000,
            ledger=self.audit_ledger,
        )
        self.runtime = MatrixRuntime(self.pages, ledger=self.audit_ledger)
        self.contract = DynamicMatrixAdapter((4, 4), (2, 2)).contract
        self.values = {
            "matrix": torch.arange(16, dtype=torch.float32).reshape(4, 4)
        }
        self.runtime.segments.create("memory", self.contract, self.values)

    def tearDown(self):
        for object_id in tuple(self.runtime.segments.active):
            self.runtime.segments.drop(object_id)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def test_patch_invalidation_records_scope_version_and_patch(self):
        resource_ledger = ResourceCostLedger(run_id="patch-invalidate")
        coordinator = InvalidationCoordinator(
            self.runtime.segments,
            resource_ledger=resource_ledger,
        )
        result = coordinator.invalidate(
            "memory",
            "local",
            "model patch changed",
            patch_id="patch-2026-12",
            model_version="model-v2",
        )
        self.assertEqual(result.object_ids, ("memory",))
        self.assertNotIn("memory", self.runtime.segments.active)
        event = resource_ledger.events()[0]
        self.assertEqual(event.event_type, "invalidate")
        self.assertEqual(event.object_id, "memory")
        self.assertEqual(event.logical_version, "0")
        self.assertEqual(event.patch_id, "patch-2026-12")
        self.assertEqual(event.model_version, "model-v2")
        self.assertEqual(event.status, "completed")
        self.assertEqual(event.metadata["scope"], "local")

    def test_failed_invalidation_is_recorded_without_publishing_drop(self):
        resource_ledger = ResourceCostLedger(run_id="patch-invalidate-failed")
        coordinator = InvalidationCoordinator(
            self.runtime.segments,
            resource_ledger=resource_ledger,
        )
        before = self.runtime.segments.active["memory"]

        def fail(_affected):
            raise RuntimeError("injected pre-publication failure")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            coordinator.invalidate(
                "memory",
                "global",
                "patch changed",
                hook=fail,
                patch_id="patch-failed",
                model_version="model-v3",
            )
        self.assertIs(self.runtime.segments.active["memory"], before)
        event = resource_ledger.events()[0]
        self.assertEqual(event.event_type, "invalidate")
        self.assertEqual(event.status, "failed")
        self.assertEqual(event.patch_id, "patch-failed")

    def test_rebuild_records_atomic_published_version(self):
        resource_ledger = ResourceCostLedger(run_id="patch-rebuild")
        coordinator = InvalidationCoordinator(
            self.runtime.segments,
            resource_ledger=resource_ledger,
        )
        root = coordinator.rebuild(
            "memory",
            self.contract,
            source=lambda _contract: self.values,
            patch_id="patch-rebuild-1",
            model_version="model-v4",
        )
        event = resource_ledger.events()[0]
        self.assertEqual(event.event_type, "rebuild")
        self.assertEqual(event.status, "completed")
        self.assertEqual(event.object_id, "memory")
        self.assertEqual(event.logical_version, str(root.generation))
        self.assertEqual(event.patch_id, "patch-rebuild-1")
        self.assertIs(self.runtime.segments.active["memory"], root)

    def test_failed_rebuild_records_failure_and_keeps_old_root(self):
        resource_ledger = ResourceCostLedger(run_id="patch-rebuild-failed")
        coordinator = InvalidationCoordinator(
            self.runtime.segments,
            resource_ledger=resource_ledger,
        )
        before = self.runtime.segments.active["memory"]

        def fail(_contract):
            raise OSError("source unavailable")

        with self.assertRaisesRegex(OSError, "source unavailable"):
            coordinator.rebuild(
                "memory",
                self.contract,
                source=fail,
                patch_id="patch-rebuild-failed",
                model_version="model-v5",
            )
        self.assertIs(self.runtime.segments.active["memory"], before)
        event = resource_ledger.events()[0]
        self.assertEqual(event.event_type, "rebuild")
        self.assertEqual(event.status, "failed")
        self.assertEqual(event.patch_id, "patch-rebuild-failed")
        self.assertEqual(event.reason, "OSError")


if __name__ == "__main__":
    unittest.main()
