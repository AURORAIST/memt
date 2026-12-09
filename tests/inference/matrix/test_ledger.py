"""Cost-attribution ledger: HBM byte-seconds, transfer/copy/generate split,
scratch peak, manifest node allocations, invalidation reasons, and physical
dedup of shared pages.

Runs on CPU; a fake clock makes byte-seconds exact and deterministic.
"""

import unittest

import torch

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime, WindowBindings
from memt_stack.inference.runtime.matrix.ledger import Ledger
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import (
    AccessPlan,
    ExecutionMode,
    ExecutionStage,
)
from tests.inference.matrix.adapters import (
    DynamicMatrixAdapter,
    FixedMatrixAdapter,
    LocalUpdate,
)


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _first_ref(segment, matrix_id="matrix"):
    descriptor = segment.descriptors[matrix_id]
    key, _tile = next(iter(descriptor.tiles()))
    return segment.table.get(key)


class LedgerApiTests(unittest.TestCase):
    """Pure ledger logic: event bumps and snapshot aggregation."""

    def setUp(self):
        self.clock = _Clock()
        self.ledger = Ledger(clock=self.clock)

    def test_transfer_copy_generate_and_manifest_bump(self):
        self.ledger.record_transfer("a", "r1", "h2d", 64, duration_ms=1.5)
        self.ledger.record_transfer("a", "r1", "d2h", 32)
        self.ledger.record_copy("a", "r1", 16)
        self.ledger.record_generate("a", "r2", 8)
        self.ledger.record_manifest_nodes("a", None, 3)
        self.ledger.record_scratch_peak("a", "r1", 128)
        snap = self.ledger.snapshot()
        obj = snap["by_object"]["a"]
        self.assertEqual(obj["h2d_bytes"], 64)
        self.assertEqual(obj["h2d_ms"], 1.5)
        self.assertEqual(obj["d2h_bytes"], 32)
        self.assertEqual(obj["copied_bytes"], 16)
        self.assertEqual(obj["generated_bytes"], 8)
        self.assertEqual(obj["manifest_nodes"], 3)
        self.assertEqual(obj["scratch_peak_bytes"], 128)
        # Request view only aggregates request-attributed (non-None) events.
        self.assertEqual(snap["by_request"]["r1"]["generated_bytes"], 0)
        self.assertEqual(snap["by_request"]["r2"]["generated_bytes"], 8)
        self.assertEqual(snap["totals"]["generated_bytes"], 8)

    def test_invalidation_recorded_per_object(self):
        self.ledger.record_invalidation("x", "schema changed")
        self.ledger.record_invalidation("x", "semantics changed")
        snap = self.ledger.snapshot()
        reasons = [r for _t, r in snap["by_object"]["x"]["invalidations"]]
        self.assertEqual(reasons, ["schema changed", "semantics changed"])
        self.assertEqual(len(snap["totals"]["invalidations"]), 2)
        # Invalidation has no request dimension.
        self.assertNotIn("x", snap["by_request"])

    def test_physical_shared_page_counted_once(self):
        """Two holders of one ref each accrue logical byte-seconds, but the
        physical total accrues the page's residency exactly once."""
        ref = object()
        nbytes = 16
        self.ledger.record_reservation("a", "r1", ref, "hbm", nbytes)
        self.ledger.record_reservation("b", "r2", ref, "hbm", nbytes)
        self.clock.advance(3.0)
        self.ledger.release_reservation("b", "r2", ref)
        # 'a' still holds it: physical residency has not ended yet.
        mid = self.ledger.snapshot()
        self.assertEqual(mid["totals"]["physical_hbm_byte_seconds"], 0.0)
        self.clock.advance(1.0)
        self.ledger.release_reservation("a", "r1", ref)
        snap = self.ledger.snapshot()
        # Logical: each holder is attributed its own hold interval.
        self.assertEqual(
            snap["by_object"]["a"]["logical_hbm_byte_seconds"], nbytes * 4.0
        )
        self.assertEqual(
            snap["by_object"]["b"]["logical_hbm_byte_seconds"], nbytes * 3.0
        )
        # Physical: the page was resident once for 4s total.
        self.assertEqual(
            snap["totals"]["physical_hbm_byte_seconds"], nbytes * 4.0
        )
        self.assertLess(
            snap["totals"]["physical_hbm_byte_seconds"],
            snap["by_object"]["a"]["logical_hbm_byte_seconds"]
            + snap["by_object"]["b"]["logical_hbm_byte_seconds"],
        )

    def test_peak_bytes_non_overlapping_holders_takes_concurrent_max(self):
        """Two holders active at different times: the aggregate peak must be
        the concurrent max (100), not the sum of per-holder peaks (200)."""
        ref_a, ref_b = object(), object()
        self.ledger.record_reservation("x", "r1", ref_a, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r1", ref_a)
        self.clock.advance(1.0)
        self.ledger.record_reservation("x", "r2", ref_b, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r2", ref_b)
        snap = self.ledger.snapshot()
        self.assertEqual(snap["totals"]["peak_bytes"], 100)
        self.assertEqual(snap["by_object"]["x"]["peak_bytes"], 100)
        self.assertEqual(snap["by_request"]["r1"]["peak_bytes"], 100)
        self.assertEqual(snap["by_request"]["r2"]["peak_bytes"], 100)

    def test_peak_bytes_overlapping_holders_equals_concurrent_sum(self):
        """Overlapping holders: aggregate peak equals the concurrent sum."""
        ref_a, ref_b = object(), object()
        self.ledger.record_reservation("x", "r1", ref_a, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.record_reservation("x", "r2", ref_b, "hbm", 60)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r2", ref_b)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r1", ref_a)
        snap = self.ledger.snapshot()
        self.assertEqual(snap["totals"]["peak_bytes"], 160)
        self.assertEqual(snap["by_object"]["x"]["peak_bytes"], 160)

    def test_peak_bytes_by_request_concurrent_max(self):
        """One request holding two objects at different times: by_request peak
        is the concurrent max, not the sum across objects."""
        ref_x, ref_y = object(), object()
        self.ledger.record_reservation("x", "R", ref_x, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "R", ref_x)
        self.clock.advance(1.0)
        self.ledger.record_reservation("y", "R", ref_y, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.release_reservation("y", "R", ref_y)
        snap = self.ledger.snapshot()
        self.assertEqual(snap["by_request"]["R"]["peak_bytes"], 100)
        self.assertEqual(snap["totals"]["peak_bytes"], 100)

    def test_peak_bytes_single_holder_unchanged(self):
        """Single-holder behaviour is identical to before the fix."""
        ref = object()
        self.ledger.record_reservation("x", "r1", ref, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r1", ref)
        snap = self.ledger.snapshot()
        self.assertEqual(snap["totals"]["peak_bytes"], 100)
        self.assertEqual(snap["by_object"]["x"]["peak_bytes"], 100)
        self.assertEqual(snap["by_request"]["r1"]["peak_bytes"], 100)

    def test_peak_bytes_is_historical_max_monotonic(self):
        """Peak is a historical max: releasing then re-pinning fewer bytes must
        not lower the recorded peak."""
        ref_a, ref_b = object(), object()
        self.ledger.record_reservation("x", "r1", ref_a, "hbm", 100)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r1", ref_a)
        self.ledger.record_reservation("x", "r1", ref_b, "hbm", 50)
        self.clock.advance(1.0)
        self.ledger.release_reservation("x", "r1", ref_b)
        snap = self.ledger.snapshot()
        self.assertEqual(snap["totals"]["peak_bytes"], 100)


class LedgerIntegrationTests(unittest.TestCase):
    """End-to-end wiring: PageManager/SegmentManager/runtime feed the ledger."""

    def setUp(self):
        self.clock = _Clock()
        self.ledger = Ledger(clock=self.clock)
        self.pages = PageManager(
            {(2, 2): 64},
            max_bytes=100_000,
            scratch_bytes=4096,
            ledger=self.ledger,
        )
        self.runtime = MatrixRuntime(self.pages)
        self.segments = self.runtime.segments
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def _create(self, object_id, adapter, values):
        self.segments.create(object_id, adapter.contract, values)

    def test_pin_attributes_logical_and_physical_byte_seconds(self):
        descriptor = MatrixDescriptor("matrix", (4, 4), (2, 2))
        contract = MemoryContract(
            (descriptor,),
            CompatibilityDescriptor("m", "dense-fp32-v1", "replace-v1", ()),
        )
        self.segments.create("x", contract, {"matrix": torch.zeros(4, 4)})
        region = descriptor.region
        stage = ExecutionStage("s", (), reads=(region,), writes=())
        access = AccessPlan(
            reads=(region,),
            stages=(stage,),
            scratch_bytes=0,
            mode=ExecutionMode.TILED,
            window_bytes=10_000,
        )
        with self.segments.snapshot("x") as snap:
            bindings = WindowBindings(
                self.segments,
                snap,
                access,
                stage,
                object_id="x",
                request_id="req1",
            )
            bindings.read_page_table(bindings._read_keys, "cpu")
            self.clock.advance(2.0)
            bindings.close()
            expected = bindings.nbytes * 2.0
        snap = self.ledger.snapshot()
        self.assertEqual(
            snap["by_object"]["x"]["logical_hbm_byte_seconds"], expected
        )
        self.assertEqual(
            snap["by_request"]["req1"]["logical_hbm_byte_seconds"], expected
        )
        self.assertEqual(
            snap["totals"]["physical_hbm_byte_seconds"], expected
        )
        self.assertGreater(snap["by_object"]["x"]["peak_bytes"], 0)

    def test_copy_and_generate_split_partial_vs_full_tile(self):
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        self._create("full", adapter, {"matrix": torch.zeros(4, 4)})
        self._create(
            "partial",
            adapter,
            {"matrix": torch.zeros(4, 4)},
        )
        # Full-tile overwrite: no COW copy, only generated content.
        self.runtime.execute(
            "full",
            adapter,
            LocalUpdate(Region("matrix", 0, 2, 0, 2), torch.ones(2, 2)),
            request_id="full-req",
        )
        # Partial-tile overwrite: COW copies the unwritten tile portion.
        self.runtime.execute(
            "partial",
            adapter,
            LocalUpdate(Region("matrix", 0, 1, 0, 2), torch.ones(1, 2)),
            request_id="partial-req",
        )
        snap = self.ledger.snapshot()
        # by_object aggregates create-time (request=None) generation too, so
        # exact update costs come from the per-request view. COW copies never
        # happen at create time, so by_object copied_bytes is update-only.
        self.assertEqual(snap["by_object"]["full"]["copied_bytes"], 0)
        self.assertEqual(snap["by_request"]["full-req"]["generated_bytes"], 16)
        self.assertEqual(snap["by_object"]["partial"]["copied_bytes"], 16)
        self.assertEqual(snap["by_request"]["partial-req"]["copied_bytes"], 16)
        self.assertEqual(snap["by_request"]["partial-req"]["generated_bytes"], 8)
        # No device transfer on CPU.
        self.assertEqual(snap["totals"]["h2d_bytes"], 0)
        self.assertEqual(snap["totals"]["d2h_bytes"], 0)

    def test_manifest_nodes_recorded_on_create_and_publish(self):
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        self._create("x", adapter, {"matrix": torch.zeros(4, 4)})
        after_create = self.ledger.snapshot()["by_object"]["x"]["manifest_nodes"]
        self.assertGreater(after_create, 0)
        self.runtime.execute(
            "x",
            adapter,
            LocalUpdate(Region("matrix", 0, 2, 0, 2), torch.ones(2, 2)),
        )
        after_publish = self.ledger.snapshot()["by_object"]["x"]["manifest_nodes"]
        self.assertGreater(after_publish, after_create)

    def test_scratch_peak_attributed_to_object_and_request(self):
        descriptor = MatrixDescriptor("matrix", (4, 4), (2, 2))
        adapter = FixedMatrixAdapter((descriptor,))
        self._create("x", adapter, {"matrix": torch.zeros(4, 4)})
        # Read-only full-working-set execution allocates scratch for the read.
        self.runtime.execute("x", adapter, None, request_id="read-req")
        snap = self.ledger.snapshot()
        self.assertGreater(snap["by_object"]["x"]["scratch_peak_bytes"], 0)
        self.assertEqual(
            snap["by_request"]["read-req"]["scratch_peak_bytes"],
            snap["by_object"]["x"]["scratch_peak_bytes"],
        )

    def test_invalidation_reason_recorded_on_incompatible_snapshot(self):
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        self._create("x", adapter, {"matrix": torch.zeros(4, 4)})
        foreign = CompatibilityDescriptor(
            "other", "different-schema-v2", "different-semantics", ()
        )
        with self.assertRaises(ValueError):
            with self.segments.snapshot("x", consumer=foreign):
                pass
        snap = self.ledger.snapshot()
        invalidations = snap["by_object"]["x"]["invalidations"]
        self.assertEqual(len(invalidations), 1)
        self.assertIn("Schema or execution semantics changed", invalidations[0][1])

    def test_cloned_objects_share_pages_counted_once_physically(self):
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        self._create("a", adapter, {"matrix": torch.zeros(4, 4)})
        self.segments.clone("a", "b")  # 'b' shares 'a's segment and pages
        ref = _first_ref(self.segments.active["a"])
        self.assertIs(ref, _first_ref(self.segments.active["b"]))
        nbytes = self.pages.nbytes_of(ref)
        with self.pages.pinned_addresses([ref], attribution=("a", "ra")):
            with self.pages.pinned_addresses([ref], attribution=("b", "rb")):
                self.clock.advance(3.0)
            # 'b' released, 'a' still holds: physical not yet accrued.
            self.assertEqual(
                self.ledger.snapshot()["totals"]["physical_hbm_byte_seconds"],
                0.0,
            )
        snap = self.ledger.snapshot()
        self.assertEqual(
            snap["by_object"]["a"]["logical_hbm_byte_seconds"], nbytes * 3.0
        )
        self.assertEqual(
            snap["by_object"]["b"]["logical_hbm_byte_seconds"], nbytes * 3.0
        )
        # Physical residency counted once despite two logical holders.
        self.assertEqual(
            snap["totals"]["physical_hbm_byte_seconds"], nbytes * 3.0
        )


class LedgerOptionalInjectionTests(unittest.TestCase):
    """ledger=None must be a no-op: existing behaviour is unchanged."""

    def test_runtime_without_ledger_still_executes(self):
        pages = PageManager(
            {(2, 2): 64}, max_bytes=100_000, scratch_bytes=4096
        )
        runtime = MatrixRuntime(pages)
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        runtime.segments.create("x", adapter.contract, {"matrix": torch.zeros(4, 4)})
        from memt_stack.inference.runtime.matrix.descriptor import Region

        runtime.execute(
            "x",
            adapter,
            LocalUpdate(Region("matrix", 0, 2, 0, 2), torch.ones(2, 2)),
        )
        self.assertIsNone(runtime.ledger)
        for name in tuple(runtime.segments.active):
            runtime.segments.drop(name)
        pages.collect()


if __name__ == "__main__":
    unittest.main()
