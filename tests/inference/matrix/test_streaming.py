"""TILED streaming execution: correctness, window budget, ordering,
candidate visibility, completion-gated release, and failure atomicity.

All tests run on CPU; the completion-gate check uses a fake deferred completion
to exercise the pin-lifetime path without a GPU.
"""

import unittest

import torch

from memt_stack.inference.runtime.matrix.execution import MatrixRuntime, WindowBindings
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import AccessPlan, ExecutionMode, ExecutionStage
from tests.inference.matrix.adapters import StreamingMatrixAdapter


class _FakeCompletion:
    def __init__(self):
        self._done = False

    def query(self):
        return self._done

    def fire(self):
        self._done = True


def _materialize(segments, segment, matrix_id="matrix"):
    descriptor = segment.descriptors[matrix_id]
    output = torch.empty(descriptor.shape)
    segments.read_into(segment, descriptor.region, output)
    return output


class StreamingExecutionTests(unittest.TestCase):
    def setUp(self):
        self.pages = PageManager({(2, 2): 64}, max_bytes=100000, scratch_bytes=1024)
        self.runtime = MatrixRuntime(self.pages)
        self.segments = self.runtime.segments
        self.adapter = StreamingMatrixAdapter((8, 8))
        self.segments.create(
            "x", self.adapter.contract, {"matrix": torch.zeros(8, 8)}
        )
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def test_plan_rejects_tiled_without_window_budget(self):
        with self.assertRaises(ValueError):
            AccessPlan(mode=ExecutionMode.TILED, window_bytes=0)

    def test_plan_rejects_cyclic_stage_dependencies(self):
        with self.assertRaises(ValueError):
            AccessPlan(
                mode=ExecutionMode.TILED,
                window_bytes=64,
                stages=(
                    ExecutionStage("a", ("b",)),
                    ExecutionStage("b", ("a",)),
                ),
            )

    def test_tiled_runs_and_preserves_dependency_order(self):
        target = torch.arange(64, dtype=torch.float32).view(8, 8)
        self.runtime.execute("x", self.adapter, {"target": target})
        # Stages form a chain s0 -> s2 -> s4 -> s6; topological order.
        self.assertEqual(self.adapter.order, ["s0", "s2", "s4", "s6"])

    def test_tiled_result_matches_oracle_and_old_root_is_preserved(self):
        target = torch.randn(8, 8)
        with self.segments.snapshot("x") as old:
            self.runtime.execute("x", self.adapter, {"target": target})
            torch.testing.assert_close(_materialize(self.segments, self.segments.active["x"]), target)
            # The pre-execution root is still readable and unchanged.
            torch.testing.assert_close(_materialize(self.segments, old), torch.zeros(8, 8))

    def test_peak_window_never_exceeds_declared_budget(self):
        target = torch.randn(8, 8)
        # Default window_bytes = 2 * stripe_bytes = 2 * (2*8*4) = 128; the
        # largest stage reads one stripe (64B) and writes one stripe (64B).
        self.runtime.execute("x", self.adapter, {"target": target})
        self.assertLessEqual(self.runtime.last_window_peak, 128)
        self.assertGreater(self.runtime.last_window_peak, 0)

    def test_tiled_rejects_oversized_window_before_pinning(self):
        target = torch.randn(8, 8)
        before = len(self.pages.records)
        # 64-byte window cannot hold a stage that reads+writes two stripes (128B).
        with self.assertRaises(MemoryError):
            self.runtime.execute(
                "x", self.adapter, {"target": target, "window_bytes": 64}
            )
        # Nothing published and no candidate pages leaked.
        self.assertEqual(len(self.pages.records), before)
        torch.testing.assert_close(
            _materialize(self.segments, self.segments.active["x"]), torch.zeros(8, 8)
        )

    def test_candidate_visibility_across_stages(self):
        target = torch.arange(64, dtype=torch.float32).view(8, 8)
        self.runtime.execute("x", self.adapter, {"target": target})
        # Stage s2 read the candidate written by s0 and must observe it.
        observed = self.adapter.observed["s2"]
        torch.testing.assert_close(observed, target[0:2, :])

    def test_window_release_is_gated_on_completion(self):
        descriptor = self.segments.active["x"].descriptors["matrix"]
        keys = [key for key, _ in descriptor.tiles()]
        with self.segments.snapshot("x") as snap:
            completion = _FakeCompletion()
            bindings = WindowBindings(
                self.segments,
                snap,
                AccessPlan(
                    reads=(descriptor.region,),
                    mode=ExecutionMode.TILED,
                    window_bytes=10**9,
                ),
                ExecutionStage("only", reads=(descriptor.region,)),
                completion=completion,
            )
            bindings.read_page_table(keys, "cpu")
            bindings.close()
            # Not confirmed yet: the pin stays pending.
            self.pages.poll()
            self.assertEqual(self.pages.metrics()["pending_uses"], 1)
            completion.fire()
            self.pages.poll()
            self.assertEqual(self.pages.metrics()["pending_uses"], 0)

    def test_tiled_failure_is_atomic(self):
        target = torch.randn(8, 8)
        before = len(self.pages.records)
        with self.assertRaises(RuntimeError):
            self.runtime.execute(
                "x", self.adapter, {"target": target, "fail_at": "s4"}
            )
        # Candidate not published; live page count returns to the snapshot baseline.
        self.assertEqual(len(self.pages.records), before)
        torch.testing.assert_close(
            _materialize(self.segments, self.segments.active["x"]), torch.zeros(8, 8)
        )
        # Stages before the failure ran; the failing stage and later ones did not.
        self.assertEqual(self.adapter.order, ["s0", "s2"])

    def test_adapter_declaring_tiled_without_execute_stage_is_rejected(self):
        adapter = self.adapter

        class _NoStageAdapter:
            contract = adapter.contract  # declares TILED

            def plan(self, descriptors, request):
                return adapter.plan(descriptors, request)

            # No execute_stage method.

        with self.assertRaises(ValueError):
            self.runtime.execute(
                "x", _NoStageAdapter(), {"target": torch.zeros(8, 8)}
            )


if __name__ == "__main__":
    unittest.main()
