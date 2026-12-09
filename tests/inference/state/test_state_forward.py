"""Per-forward bindings, batching, padding and failure semantics."""

import unittest
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import CapacityError, ReceiptStatus, SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.execution.memory_graph import replay_slots
from memt_stack.inference.runtime.session.prepared import prepare_group
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import Compute, batch, slot
from tests.inference.fixtures.state_fixtures import execution_pool as pool


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.runtime = MemoryRuntime(pool())
        self.sessions = self.runtime.worker_sessions
        for name, value in (("a", 10), ("b", 20), ("c", 30)):
            self.sessions.create(name)
            for layer in self.runtime.pool.storage:
                self.runtime.pool.write_layer(
                    slot(self.sessions, self.sessions.sessions[name]),
                    layer,
                    torch.full((1, 1, 2, 2), float(value)),
                )

    def test_begin_resolution_failure_is_atomic(self):
        self.sessions.prepare("memt|a|query|q")
        self.sessions.prepare("memt|b|query|q")
        self.sessions.states.release(self.sessions.sessions["b"])
        with self.assertRaises(SessionError):
            self.runtime.begin(batch(["memt|a|query|q", "memt|b|query|q"]))
        self.assertIsNone(self.runtime.plan)
        self.assertFalse(self.runtime._resolved_states)
        self.assertFalse(self.runtime._prepared_groups)

    def test_materialization_budget_fails_admission_without_corruption(self):
        gpu = PagedStatePool(
            {2: (1, 1, 2, 2), 5: (1, 1, 2, 2)},
            max_sessions_per_rank=8,
            max_inflight_commits_per_rank=1,
            device="cpu",
            gpu_slots=2,
        )
        runtime = MemoryRuntime(gpu)
        sessions = runtime.worker_sessions
        for name in "abc":
            sessions.create(name)
        for name in ("a", "b"):
            rid = f"memt|{name}|query|q"
            sessions.prepare(rid)
            runtime.begin(batch([rid]))
            for layer in (2, 5):
                runtime.run_layer(layer, torch.ones(1, 2), torch.empty(1, 2), Compute())
            runtime.finish(True)
            sessions.fence(name)
        sessions.prepare("memt|c|query|q")
        with self.assertRaisesRegex(CapacityError, "budget exhausted"):
            runtime.begin(batch(["memt|c|query|q"]))
        self.assertIsNone(runtime.plan)
        out = torch.empty(1, 2)
        runtime.begin(batch(["memt|a|query|q2"]))
        runtime.run_layer(2, torch.ones(1, 2), out, Compute())
        runtime.run_layer(5, torch.ones(1, 2), out, Compute())
        runtime.finish(True)
        sessions.fence("a")
        runtime.close()

    def test_create_defers_the_first_slot_until_admission(self):
        runtime = MemoryRuntime(pool())
        sessions = runtime.worker_sessions
        before = runtime.pool.free_slots
        sessions.create("only")
        handle = sessions.sessions["only"]
        self.assertIsNone(sessions.states.inspect(handle).gpu_slot)
        self.assertEqual(runtime.pool.free_slots, before)
        sessions.prepare("memt|only|query|q")
        runtime.begin(batch(["memt|only|query|q"]))
        self.assertIsNotNone(sessions.states.inspect(handle).gpu_slot)
        self.assertEqual(runtime.pool.free_slots, before - 1)
        for layer in (2, 5):
            runtime.run_layer(layer, torch.ones(1, 2), torch.empty(1, 2), Compute())
        runtime.finish(True)
        sessions.fence("only")
        runtime.close()

    def test_commit_reads_published_and_writes_its_own_destination(self):
        self.sessions.begin("b", "t")
        candidate = self.sessions.transactions["b"].candidate
        record = self.sessions.states.inspect(candidate)
        self.assertTrue(record.destination)
        self.assertIsNone(record.gpu_slot)
        rid = "memt|b|commit:2|c"
        self.sessions.prepare(rid, "t")
        self.runtime.begin(batch([rid], [2]))
        published = self.sessions.sessions["b"]
        bound = self.runtime._resolved_states[rid]
        self.assertEqual(bound.handle, published)
        self.assertEqual(bound.write_handle, candidate)
        self.assertNotEqual(bound.slot_id, bound.write_slot_id)
        hidden = torch.full((2, 2), 4.0)
        for layer in (2, 5):
            self.runtime.run_layer(layer, hidden, torch.empty(2, 2), Compute())
            self.assertTrue(
                torch.all(self.runtime.pool.read_layer(bound.slot_id, layer) == 20)
            )
            writer = self.runtime._matrix_step._writers[bound.write_slot_id]
            key = next(
                key
                for key in writer.transaction.owned
                if key.matrix_id == f"layer.{layer}.head.0"
            )
            candidate_page = writer.segments.pages._view(writer.transaction.owned[key])
            self.assertTrue(torch.all(candidate_page == 36))
        self.runtime.finish(True)
        record = self.sessions.states.inspect(candidate)
        self.assertFalse(record.destination)
        self.assertEqual(record.content_version, 1)

    def test_destination_admission_allocates_a_slot_without_transfer(self):
        from memt_stack.inference.runtime.residency.types import ResidencyRequest

        handle = self.sessions.states.create_destination(3)
        before = self.runtime.pool.free_slots
        lease = self.runtime.residency.acquire([ResidencyRequest(handle, write=True)])
        record = self.sessions.states.inspect(handle)
        self.assertEqual(record.gpu_slot, lease.states[0].physical)
        self.assertEqual((record.gpu_version, record.content_version), (3, 3))
        self.assertEqual(self.runtime.pool.free_slots, before - 1)
        with self.assertRaises(SessionError):
            self.runtime.residency.acquire([ResidencyRequest(handle)])
        self.runtime.residency.cancel(lease)
        self.sessions.states.reclaimer.retire(handle)
        self.assertEqual(self.runtime.pool.free_slots, before)

    def test_mixed_order_across_layers_and_feature_flags(self):
        for cache, read in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(cache=cache, read=read):
                self.setUp()
                self.runtime.metadata_cache, self.runtime.slot_read = cache, read
                self.sessions.begin("b", "t")
                rids = ["memt|c|query|q", "memt|a|query|q", "memt|b|commit:2|c"]
                for rid in rids:
                    self.sessions.prepare(rid, "t" if "commit" in rid else None)
                plan = self.runtime.begin(batch(rids, [1, 1, 2]))
                bindings = self.runtime._resolved_states.copy()
                group = prepare_group(
                    plan,
                    self.sessions,
                    torch.device("cpu"),
                    resolved_states=bindings,
                    commit=False,
                    slot_read=True,
                )
                self.assertEqual(group.slot_ids, (2, 0))
                self.assertEqual(
                    group.state_handles, tuple(bindings[rid].handle for rid in rids[:2])
                )
                self.assertEqual(group.slot_generations, (1, 1))
                self.assertEqual(group.state_versions, (0, 0))
                self.assertEqual(group.slots.dtype, torch.int64)
                hidden = torch.arange(8, dtype=torch.float32).reshape(4, 2)
                expected = hidden + torch.tensor([[30], [10], [20], [20]])
                for layer in (2, 5):
                    output = torch.empty_like(hidden)
                    self.runtime.run_layer(layer, hidden, output, Compute())
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    self.assertEqual(self.runtime._resolved_states, bindings)
                self.runtime.finish(True)
                candidate = self.sessions.transactions["b"].candidate
                self.assertEqual(
                    self.sessions.states.resolve(candidate).content_version, 1
                )
                for layer in self.runtime.pool.storage:
                    self.assertTrue(
                        torch.all(
                            self.runtime.pool.read_layer(
                                slot(self.sessions, candidate), layer
                            )
                            == 42
                        )
                    )
                    self.assertTrue(
                        torch.all(self.runtime.pool.read_layer(1, layer) == 20)
                    )
                self.assertFalse(self.runtime._resolved_states)
                self.assertFalse(self.runtime._prepared_groups)

    def test_failure_or_missing_layer_does_not_advance_receipts(self):
        for success in (False, True):
            with self.subTest(success=success):
                self.setUp()
                self.sessions.begin("a", "t")
                rid = "memt|a|commit:1|c"
                self.sessions.prepare(rid, "t")
                self.runtime.begin(batch([rid]))
                self.runtime.run_layer(
                    2, torch.ones(1, 2), torch.empty(1, 2), Compute()
                )
                if success:
                    with self.assertRaises(SessionError):
                        self.runtime.finish(True)
                else:
                    self.runtime.finish(False)
                candidate = self.sessions.transactions["a"].candidate
                self.assertEqual(
                    self.sessions.states.inspect(candidate).content_version, 0
                )
                self.assertTrue(self.sessions.states.inspect(candidate).poisoned)
                self.assertIsNone(self.sessions.states.inspect(candidate).gpu_version)
                with self.assertRaises(SessionError):
                    self.sessions.states.resolve(candidate)
                self.assertEqual(
                    self.sessions.transactions["a"].receipts["c"], ReceiptStatus.PENDING
                )
                self.sessions.fence("a")
                with self.assertRaises(SessionError):
                    self.sessions.publish("a", "t")
                self.assertIsNone(self.runtime.plan)
                self.assertFalse(self.runtime._resolved_states)

    def test_layers_and_replay_only_use_the_begin_binding(self):
        rid = "memt|a|query|q"
        self.sessions.prepare(rid)
        self.runtime.begin(batch([rid], decode=True))
        record = self.sessions.states.resolve(self.sessions.sessions["a"])
        record.content_version += 1
        with patch.object(
            self.sessions.states, "resolve", side_effect=AssertionError("late resolve")
        ):
            for layer in (2, 5):
                self.runtime.run_layer(
                    layer, torch.ones(1, 2), torch.empty(1, 2), Compute()
                )
            self.assertEqual(replay_slots(self.runtime, 2), (0, -1))
            group = next(v for v in self.runtime._prepared_groups.values() if v)
            self.assertEqual(group.state_versions, (0,))
            self.runtime.finish(True)

    def test_retired_requests_and_idle_batches(self):
        for idle in (False, True):
            self.runtime.begin(batch(["memt|a|query|late"], idle=idle))
            self.assertFalse(self.runtime.plan.samples)
            self.runtime.finish(True)

    def test_padded_decode_and_replay_preserve_row_order(self):
        self.runtime.slot_read = self.runtime.padded_decode_query = True
        rids = ["memt|c|query|q", "retired", "memt|a|query|q"]
        for rid in (rids[0], rids[2]):
            self.sessions.prepare(rid)
        self.runtime.begin(batch(rids, decode=True))
        self.assertEqual(replay_slots(self.runtime, 5), (2, -1, 0, -1, -1))
        hidden = torch.ones(5, 2)
        for layer in (2, 5):
            output = torch.empty_like(hidden)
            self.runtime.run_layer(layer, hidden, output, Compute())
            torch.testing.assert_close(
                output,
                torch.tensor(
                    [[31, 31], [0, 0], [11, 11], [0, 0], [0, 0]], dtype=torch.float32
                ),
            )
        self.runtime.finish(True)

    def test_replay_masks_disabled_memory_and_rejects_small_capacity(self):
        self.sessions.set_memory_read("a", False)
        for rid in ("memt|a|query|q", "memt|c|query|q"):
            self.sessions.prepare(rid)
        self.runtime.begin(batch(["memt|a|query|q", "memt|c|query|q"], decode=True))
        self.assertEqual(replay_slots(self.runtime, 3), (-1, 2, -1))
        with self.assertRaises(RuntimeError):
            replay_slots(self.runtime, 1)
        self.runtime.finish(False)

    def test_abort_during_forward_retires_candidate_until_writer_finishes(self):
        self.sessions.begin("a", "t")
        rid = "memt|a|commit:1|c"
        self.sessions.prepare(rid, "t")
        candidate = self.sessions.transactions["a"].candidate
        self.runtime.begin(batch([rid]))
        self.runtime.run_layer(2, torch.ones(1, 2), torch.empty(1, 2), Compute())
        self.sessions.abort("a", "t")
        self.assertIn(candidate, self.sessions.states.records)
        self.assertIn(candidate, self.sessions.states.reclaimer.retired)
        self.runtime.finish(False)
        self.assertNotIn(candidate, self.sessions.states.records)
        self.assertTrue(torch.all(self.runtime.pool.read_layer(0, 2) == 10))

    def test_reset_with_query_pin_retains_old_state_until_gpu_completion(self):
        from memt_stack.inference.runtime.residency.types import ResidencyRequest

        class Completion:
            ready = False

            def query(self):
                return self.ready

        old = self.sessions.sessions["a"]
        lease = self.runtime.residency.acquire((ResidencyRequest(old),))
        event = Completion()
        self.sessions.reset("a")
        self.assertNotEqual(self.sessions.sessions["a"], old)
        self.runtime.residency.release(lease, event)
        self.assertIn(old, self.sessions.states.records)
        event.ready = True
        self.runtime.residency.poll()
        self.assertNotIn(old, self.sessions.states.records)
        self.assertFalse(self.sessions.status("a")["has_memory"])

    def test_repeated_commit_accumulates_candidate_and_preserves_published(self):
        for cache, slot_read in ((False, False), (True, True)):
            with self.subTest(cache=cache, slot_read=slot_read):
                self.setUp()
                self.runtime.metadata_cache, self.runtime.slot_read = cache, slot_read
                self.sessions.begin("a", "t")
                candidate = self.sessions.transactions["a"].candidate
                published = self.sessions.sessions["a"]
                for step in range(3):
                    rid = f"memt|a|commit:1|step{step}"
                    self.sessions.prepare(rid, "t")
                    self.runtime.begin(batch([rid]))
                    binding = self.runtime._resolved_states[rid]
                    self.assertEqual(
                        binding.handle, published if step == 0 else candidate
                    )
                    for layer in self.runtime.pool.storage:
                        self.runtime.run_layer(
                            layer, torch.ones(1, 2), torch.empty(1, 2), Compute()
                        )
                    self.runtime.finish(True)
                    self.sessions.fence("a")
                    physical = self.sessions.states.resolve(candidate).physical.slot_id
                    self.assertTrue(
                        torch.all(
                            self.runtime.pool.read_layer(physical, 2) == 12 + 2 * step
                        )
                    )
                    self.assertTrue(torch.all(self.runtime.pool.read_layer(0, 2) == 10))
                self.sessions.publish("a", "t")
                self.assertEqual(self.sessions.sessions["a"], candidate)
                self.runtime.close()
