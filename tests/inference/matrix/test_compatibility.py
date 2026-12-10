"""Stage 6: four compatibility outcomes, dependency-closure reuse, conversion
verification, scoped invalidation and audit evidence. CPU only."""

import unittest
from dataclasses import replace

import torch

from memt_stack.inference.runtime.matrix.compatibility import (
    Compatibility,
    CompatibilityDescriptor,
    DependencyClosureCompatibility,
    ExactCompatibility,
    SchemaTransform,
    require_compatible,
)
from memt_stack.inference.runtime.matrix.conversion import ConversionFailure, convert
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.invalidation import (
    InvalidationCoordinator,
    InvalidationScope,
    RebuildUnavailable,
)
from memt_stack.inference.runtime.matrix.ledger import Ledger
from memt_stack.inference.runtime.matrix.pages import PageManager
from tests.inference.matrix.adapters import DynamicMatrixAdapter


def _descriptor(schema="dense-fp32-v1", semantics="region-assignment-v1", deps=None):
    if deps is None:
        deps = (("algorithm", "coordinate-writes-v1"),)
    return CompatibilityDescriptor("dynamic-matrix", schema, semantics, deps)


def _transform(source, target, **options):
    return SchemaTransform(source, target, **options)


class CompatibilityPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = DependencyClosureCompatibility(
            [_transform("dense-fp32-v1", "transposed-fp32-v1", axis_order=(1, 0))]
        )

    def test_four_outcomes_are_complete_and_exclusive(self):
        source = _descriptor(deps=(("algorithm", "v1"), ("layout", "row")))
        reusable = _descriptor(deps=(("algorithm", "v1"),))
        transformable = _descriptor(schema="transposed-fp32-v1", deps=(("algorithm", "v1"),))
        invalid = _descriptor(deps=(("algorithm", "v2"),))
        unknown = _descriptor(deps=())

        statuses = [
            self.policy.check(source, target).status
            for target in (reusable, transformable, invalid, unknown)
        ]
        self.assertEqual(
            statuses,
            [
                Compatibility.REUSABLE,
                Compatibility.TRANSFORMABLE,
                Compatibility.INVALID,
                Compatibility.UNKNOWN,
            ],
        )
        # Exactly one outcome per input: repeated checks are deterministic.
        for target in (reusable, transformable, invalid, unknown):
            self.assertEqual(
                self.policy.check(source, target), self.policy.check(source, target)
            )

    def test_dependency_closure_ignores_unrelated_components(self):
        source = _descriptor(deps=(("algorithm", "v1"), ("layout", "row")))
        target = _descriptor(deps=(("algorithm", "v1"),))
        self.assertEqual(
            self.policy.check(source, target).status, Compatibility.REUSABLE
        )
        # The previous exact policy refused reuse when any dependency differed.
        self.assertEqual(
            ExactCompatibility().check(source, target).status, Compatibility.UNKNOWN
        )

    def test_unknown_when_a_required_fingerprint_is_missing(self):
        source = _descriptor(deps=(("algorithm", "v1"),))
        target = _descriptor(deps=(("algorithm", "v1"), ("layout", "row")))
        decision = self.policy.check(source, target)
        self.assertEqual(decision.status, Compatibility.UNKNOWN)
        self.assertIn("layout", decision.reason)

    def test_unknown_is_fail_closed(self):
        source = _descriptor(deps=(("algorithm", "v1"),))
        target = _descriptor(deps=())
        self.assertEqual(
            self.policy.check(source, target).status, Compatibility.UNKNOWN
        )
        with self.assertRaisesRegex(ValueError, "unknown"):
            require_compatible(self.policy, source, target)

    def test_unmappable_schema_is_invalid(self):
        source = _descriptor(deps=(("algorithm", "v1"),))
        target = _descriptor(schema="sparse-fp32-v1", deps=(("algorithm", "v1"),))
        decision = self.policy.check(source, target)
        self.assertEqual(decision.status, Compatibility.INVALID)
        self.assertIsNone(decision.transform)

    def test_duplicate_transform_registration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.policy.register(
                _transform("dense-fp32-v1", "transposed-fp32-v1", axis_order=(1, 0))
            )


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.policy = DependencyClosureCompatibility(
            [_transform("dense-fp32-v1", "transposed-fp32-v1", axis_order=(1, 0))]
        )
        self.source = _descriptor()
        self.target = _descriptor(schema="transposed-fp32-v1")

    def test_transformable_conversion_is_numerically_equivalent(self):
        decision = self.policy.check(self.source, self.target)
        self.assertEqual(decision.status, Compatibility.TRANSFORMABLE)
        self.assertIsNotNone(decision.transform)
        value = torch.arange(12, dtype=torch.float32).view(3, 4)
        produced = convert(self.policy, self.source, self.target, value, expected=value.T)
        torch.testing.assert_close(produced, value.T, rtol=0, atol=0)

    def test_failed_verification_is_invalid(self):
        value = torch.arange(12, dtype=torch.float32).view(3, 4)
        wrong = torch.zeros(4, 3)
        with self.assertRaises(ConversionFailure) as raised:
            convert(self.policy, self.source, self.target, value, expected=wrong)
        self.assertEqual(raised.exception.decision.status, Compatibility.INVALID)
        self.assertIn("numerically equivalent", raised.exception.decision.reason)

    def test_failed_application_is_invalid(self):
        with self.assertRaises(ConversionFailure) as raised:
            convert(self.policy, self.source, self.target, torch.zeros(2, 2, 2))
        self.assertEqual(raised.exception.decision.status, Compatibility.INVALID)

    def test_non_transformable_decision_cannot_convert(self):
        value = torch.zeros(2, 2)
        self.assertIs(convert(self.policy, self.source, self.source, value), value)
        unknown_target = _descriptor(deps=())
        with self.assertRaises(ConversionFailure) as raised:
            convert(self.policy, self.source, unknown_target, value)
        self.assertEqual(raised.exception.decision.status, Compatibility.UNKNOWN)


class ScopedInvalidationTests(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger()
        self.pages = PageManager({(2, 2): 64}, max_bytes=100_000, ledger=self.ledger)
        self.runtime = MatrixRuntime(self.pages, ledger=self.ledger)
        self.segments = self.runtime.segments
        self.adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        self.coordinator = InvalidationCoordinator(self.segments, ledger=self.ledger)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def _create(self, object_id, parents=(), rebuild_source=None):
        self.segments.create(
            object_id, self.adapter.contract, {"matrix": torch.zeros(4, 4)}
        )
        self.coordinator.register(
            object_id, parents=parents, rebuild_source=rebuild_source
        )

    def _family(self):
        self._create("ancestor", rebuild_source="checkpoint")
        self._create("left", parents=("ancestor",))
        self._create("right", parents=("ancestor",))
        self._create("unrelated")

    def test_local_scope_invalidates_only_the_subject(self):
        self._family()
        result = self.coordinator.invalidate("left", "local", "dependency changed")
        self.assertEqual(result.object_ids, ("left",))
        self.assertEqual(
            set(self.segments.active), {"ancestor", "right", "unrelated"}
        )

    def test_upstream_scope_invalidates_the_whole_subtree(self):
        self._family()
        result = self.coordinator.invalidate(
            "ancestor", InvalidationScope.UPSTREAM, "shared ancestor changed"
        )
        self.assertEqual(result.object_ids, ("ancestor", "left", "right"))
        self.assertEqual(set(self.segments.active), {"unrelated"})

    def test_global_scope_invalidates_every_active_root(self):
        self._family()
        result = self.coordinator.invalidate("left", "global", "semantics changed")
        self.assertEqual(
            result.object_ids, ("ancestor", "left", "right", "unrelated")
        )
        self.assertFalse(self.segments.active)

    def test_injected_failure_keeps_active_roots_readable(self):
        self._family()
        before = {
            name: dict(self.segments.active[name].table.items())
            for name in self.segments.active
        }

        def fail(affected):
            raise RuntimeError(f"injected invalidation failure over {affected}")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            self.coordinator.invalidate("ancestor", "upstream", "boom", hook=fail)
        self.assertEqual(set(self.segments.active), set(before))
        for name in before:
            self.assertEqual(dict(self.segments.active[name].table.items()), before[name])
        output = torch.empty(4, 4)
        self.segments.read_into(
            self.segments.active["left"],
            self.adapter.contract.matrices[0].region,
            output,
        )
        self.assertTrue(torch.equal(output, torch.zeros(4, 4)))

    def test_missing_rebuild_source_is_rejected_and_recorded(self):
        self._create("orphan")
        with self.assertRaises(RebuildUnavailable):
            self.coordinator.require_rebuild_source("orphan")
        invalidations = self.ledger.snapshot()["by_object"]["orphan"]["invalidations"]
        self.assertTrue(any("No rebuild source" in item[1] for item in invalidations))
        self.assertIn("orphan", self.segments.active)
        # An opt-in rebuild gate refuses the whole invalidation before mutation.
        with self.assertRaises(RebuildUnavailable):
            self.coordinator.invalidate(
                "orphan", "local", "needs rebuild", require_rebuild=True
            )
        self.assertIn("orphan", self.segments.active)

    def test_rebuild_after_invalidation_publishes_next_generation(self):
        value = torch.arange(16, dtype=torch.float32).view(4, 4)
        self._create(
            "rebuildable",
            rebuild_source=lambda contract: {"matrix": value.clone()},
        )
        original_generation = self.segments.active["rebuildable"].generation
        self.coordinator.invalidate("rebuildable", "local", "patch changed")
        self.assertNotIn("rebuildable", self.segments.active)

        rebuilt = self.coordinator.rebuild("rebuildable", self.adapter.contract)
        self.assertEqual(rebuilt.generation, original_generation + 1)
        self.assertIn("rebuildable", self.segments.active)
        output = torch.empty_like(value)
        self.segments.read_into(
            rebuilt, self.adapter.contract.matrices[0].region, output
        )
        self.assertTrue(torch.equal(output, value))
        self.assertNotIn("rebuildable", self.coordinator._invalidated_generations)

    def test_failed_rebuild_after_invalidation_keeps_object_unpublished(self):
        self._create(
            "broken",
            rebuild_source=lambda _contract: (_ for _ in ()).throw(
                RuntimeError("injected rebuild source failure")
            ),
        )
        self.coordinator.invalidate("broken", "local", "patch changed")
        with self.assertRaisesRegex(RuntimeError, "injected rebuild source failure"):
            self.coordinator.rebuild("broken", self.adapter.contract)
        self.assertNotIn("broken", self.segments.active)
        self.assertIn("broken", self.coordinator._invalidated_generations)
        self.assertFalse(any(name.startswith("__rebuild__") for name in self.segments.active))

    def test_decisions_and_invalidations_are_audited(self):
        self._create("audited")
        segment = self.segments.active["audited"]
        require_compatible(
            self.segments.policy,
            segment.compatibility,
            self.adapter.contract.compatibility,
            ledger=self.ledger,
            object_id="audited",
        )
        self.coordinator.invalidate("audited", "local", "schema migration")
        snapshot = self.ledger.snapshot()
        decisions = snapshot["by_object"]["audited"]["decisions"]
        self.assertTrue(decisions)
        _clock, status, reason, fingerprint = decisions[-1]
        self.assertEqual(status, str(Compatibility.REUSABLE))
        self.assertIn("schema identical", reason)
        self.assertTrue(fingerprint)
        invalidations = snapshot["by_object"]["audited"]["invalidations"]
        self.assertEqual(len(invalidations), 1)
        self.assertEqual(invalidations[0][1], "local: schema migration")


class ReuseWithoutCopyTests(unittest.TestCase):
    def test_reusable_snapshot_copies_no_pages(self):
        ledger = Ledger()
        pages = PageManager({(2, 2): 64}, max_bytes=100_000, ledger=ledger)
        runtime = MatrixRuntime(pages, ledger=ledger)
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        runtime.segments.create(
            "x", adapter.contract, {"matrix": torch.zeros(4, 4)}
        )
        try:
            with runtime.segments.snapshot(
                "x", consumer=adapter.contract.compatibility
            ) as snapshot:
                self.assertIsNotNone(snapshot.table)
            record = ledger.snapshot()["by_object"]["x"]
            self.assertEqual(record["copied_bytes"], 0)
            self.assertEqual(record["decisions"][-1][1], str(Compatibility.REUSABLE))
        finally:
            runtime.segments.drop("x")
            pages.collect()


class IncompatibleConsumerIsAuditedTests(unittest.TestCase):
    def test_incompatible_snapshot_records_decision_and_invalidation(self):
        ledger = Ledger()
        pages = PageManager({(2, 2): 64}, max_bytes=100_000, ledger=ledger)
        runtime = MatrixRuntime(pages, ledger=ledger)
        adapter = DynamicMatrixAdapter((4, 4), (2, 2))
        runtime.segments.create("x", adapter.contract, {"matrix": torch.zeros(4, 4)})
        foreign = replace(
            adapter.contract.compatibility,
            dependencies=(("algorithm", "coordinate-writes-v2"),),
        )
        try:
            with self.assertRaisesRegex(ValueError, "invalid"):
                with runtime.segments.snapshot("x", consumer=foreign):
                    pass
            record = ledger.snapshot()["by_object"]["x"]
            self.assertEqual(record["decisions"][-1][1], str(Compatibility.INVALID))
            self.assertTrue(record["invalidations"])
        finally:
            runtime.segments.drop("x")
            pages.collect()


class DescriptorValidationTests(unittest.TestCase):
    def test_transform_rejects_identity_and_bad_orders(self):
        with self.assertRaises(ValueError):
            SchemaTransform("dense-fp32-v1", "dense-fp32-v1")
        with self.assertRaises(ValueError):
            SchemaTransform("a", "b", axis_order=(0, 0))
        with self.assertRaises(ValueError):
            SchemaTransform("a", "b", pad=((-1, 0),))
