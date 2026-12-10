"""R1e live MemoryRuntime lifecycle on the actual GMMR CPU storage runtime."""

import unittest

import torch

try:
    import memt_stack.matrix_memory as gmmr
except ModuleNotFoundError as error:
    if error.name != "memt_stack.matrix_memory":
        raise
    gmmr = None

from memt_stack.inference.protocol import ReceiptStatus, SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import Compute, batch


@unittest.skipIf(gmmr is None, "GMMR optional dependency not installed")
class ExternalForwardTests(unittest.TestCase):
    def setUp(self):
        self.store = gmmr.Runtime.open(device="cpu")
        self.addCleanup(self.store.close)
        pool = PagedStatePool(
            {2: (1, 1, 2, 2), 5: (1, 1, 2, 2)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=2,
            device="cpu",
            external_storage=True,
        )
        self.runtime = MemoryRuntime(pool, gmmr_runtime=self.store, gmmr_page_bytes=16)
        self.addCleanup(self.close_runtime)
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")
        self.compute = Compute()

    def close_runtime(self):
        if self.runtime.plan is not None:
            self.runtime.finish(False)
        self.runtime.close()

    def forward(self, rid, *, transaction=None, value=1.0, success=True, layers=(2, 5)):
        self.sessions.prepare(rid, transaction)
        self.runtime.begin(batch([rid]))
        outputs = []
        for layer in layers:
            hidden = torch.full((1, 2), float(value), dtype=torch.float32)
            out = torch.empty_like(hidden)
            self.runtime.run_layer(layer, hidden, out, self.compute)
            outputs.append(out)
        self.runtime.finish(success)
        self.sessions.fence("a", rid)
        return outputs

    def test_query_commit_accumulation_publish(self):
        original = self.sessions.sessions["a"]
        self.assertIsNone(self.sessions.states.inspect(original).external_slot)
        for out in self.forward("memt|a|query|q0"):
            torch.testing.assert_close(out, torch.ones(1, 2))
        self.sessions.begin("a", "t")
        for out in self.forward("memt|a|commit:1|c1", transaction="t", value=2):
            torch.testing.assert_close(out, torch.full((1, 2), 2.0))
        txn = self.sessions.transactions["a"]
        self.assertEqual(self.sessions.sessions["a"], original)
        self.assertEqual(txn.receipts["c1"], ReceiptStatus.APPLIED)
        candidate = self.sessions.states.resolve(txn.candidate)
        self.assertEqual(candidate.content_version, 1)
        for out in self.forward("memt|a|commit:1|c2", transaction="t", value=3):
            torch.testing.assert_close(out, torch.full((1, 2), 7.0))
        self.assertEqual(candidate.content_version, 2)
        for out in self.forward("memt|a|query|q1"):
            torch.testing.assert_close(out, torch.ones(1, 2))
        self.sessions.publish("a", "t")
        self.assertNotEqual(self.sessions.sessions["a"], original)
        for out in self.forward("memt|a|query|q2"):
            torch.testing.assert_close(out, torch.full((1, 2), 11.0))
        self.assertEqual(self.store.stats().active_snapshot_count, 0)
        self.assertEqual(self.runtime.pool.nbytes, 0)

    def test_failed_forward_does_not_publish(self):
        original = self.sessions.sessions["a"]
        self.sessions.begin("a", "t")
        self.forward("memt|a|commit:1|bad", transaction="t", success=False, layers=(2,))
        txn = self.sessions.transactions["a"]
        self.assertTrue(self.sessions.states.inspect(txn.candidate).poisoned)
        self.assertEqual(txn.receipts["bad"], ReceiptStatus.ABORTED)
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        self.sessions.abort("a", "t")
        self.assertEqual(self.sessions.sessions["a"], original)
        self.assertEqual(self.store.stats().active_snapshot_count, 0)
        self.assertFalse(self.runtime.residency.pins.active)

    def test_missing_layer_cannot_acknowledge(self):
        self.sessions.begin("a", "t")
        rid = "memt|a|commit:1|missing"
        self.sessions.prepare(rid, "t")
        self.runtime.begin(batch([rid]))
        self.runtime.run_layer(2, torch.ones(1, 2), torch.empty(1, 2), self.compute)
        with self.assertRaisesRegex(SessionError, "Not all"):
            self.runtime.finish(True)
        self.assertIsNone(self.runtime.plan)
        self.assertEqual(self.sessions.transactions["a"].receipts["missing"], ReceiptStatus.PENDING)
        self.sessions.abort("a", "t")
        self.assertEqual(self.store.stats().active_snapshot_count, 0)

    def test_live_vabp_requires_native_pipeline_and_positive_window(self):
        pool = PagedStatePool(
            {2: (1, 1, 2, 2)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cpu",
            external_storage=True,
        )
        with self.assertRaisesRegex(ValueError, "requires native GMMR execution"):
            MemoryRuntime(pool, gmmr_runtime=self.store, matrix_memory_vabp=True)
        with self.assertRaisesRegex(ValueError, "two-slot pipeline"):
            MemoryRuntime(
                pool,
                gmmr_runtime=self.store,
                gmmr_native=True,
                matrix_memory_vabp=True,
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            MemoryRuntime(
                pool,
                gmmr_runtime=self.store,
                gmmr_ready_window=0,
            )

    def test_graph_and_multiple_writers_rejected_before_admission(self):
        self.sessions.prepare("memt|a|query|q")
        with self.assertRaisesRegex(ValueError, "graph capture"):
            self.runtime.begin(batch(["memt|a|query|q"]), graph=True)
        self.sessions.fence("a")
        self.sessions.create("b")
        for name in ("a", "b"):
            self.sessions.begin(name, "t")
            self.sessions.prepare(f"memt|{name}|commit:1|c", "t")
        with self.assertRaisesRegex(ValueError, "one commit"):
            self.runtime.begin(batch(["memt|a|commit:1|c", "memt|b|commit:1|c"]))
        self.assertIsNone(self.runtime.plan)
        self.assertEqual(self.store.stats().object_count, 0)


if __name__ == "__main__":
    unittest.main()
