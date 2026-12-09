"""Session transaction isolation and publication lifecycle."""

import unittest
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import (
    CapacityError,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from memt_stack.inference.runtime.state.device import StatePool
from tests.inference.fixtures.state_fixtures import pool, slot


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.pool = pool()
        self.sessions = WorkerSessions(self.pool)
        self.states = self.sessions.states
        self.sessions.create("a")
        self.published = self.sessions.sessions["a"]

    def test_materialization_budget_error_is_actionable(self):
        gpu = StatePool(
            {2: (1, 1, 2, 2)},
            max_sessions_per_rank=4,
            max_inflight_commits_per_rank=1,
            device="cpu",
            gpu_slots=2,
        )
        sessions = WorkerSessions(gpu)
        for name in ("a", "b", "c"):
            sessions.create(name)
        sessions.states.materialize(sessions.sessions["a"])
        sessions.states.materialize(sessions.sessions["b"])
        with self.assertRaisesRegex(CapacityError, "budget exhausted"):
            sessions.states.materialize(sessions.sessions["c"])

    def test_create_limits_and_unknown_session(self):
        with self.assertRaises(SessionError):
            self.sessions.create("a")
        with self.assertRaises(SessionError):
            self.sessions.create("b", source="missing")
        with self.assertRaises(UnknownSessionError):
            self.sessions.require("missing")
        self.sessions.create("b")
        self.sessions.create("c")
        with self.assertRaises(CapacityError):
            self.sessions.create("d")

    def test_clone_uses_published_even_with_open_transaction(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.states.materialize_destination(candidate)
        for storage in self.pool.storage.values():
            storage[slot(self.sessions, candidate)].fill_(7)
        self.states.mark_commit_applied(candidate)
        self.sessions.create("b", source="a", memory_read=False)
        cloned = self.sessions.sessions["b"]
        self.assertFalse(self.sessions.memory_read["b"])
        self.assertFalse(self.states.resolve(cloned).has_memory)
        for storage in self.pool.storage.values():
            self.assertEqual(
                torch.count_nonzero(storage[slot(self.sessions, cloned)]), 0
            )

    def test_begin_idempotency_capacity_and_lazy_destination(self):
        before = self.pool.free_slots
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        record = self.states.inspect(candidate)
        self.assertTrue(record.destination)
        self.assertIsNone(record.gpu_slot)
        self.assertEqual(self.pool.free_slots, before)
        self.sessions.begin("a", "t")
        self.assertEqual(self.sessions.transactions["a"].candidate, candidate)
        with self.assertRaises(SessionError):
            self.sessions.begin("a", "other")
        self.sessions.create("b")
        self.sessions.begin("b", "u")
        self.sessions.create("c")
        with self.assertRaises(CapacityError):
            self.sessions.begin("c", "v")

    def test_multiple_commits_then_publish_swaps_handle_without_copy(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        for n in (1, 2):
            rid = f"memt|a|commit:2|c{n}"
            self.sessions.prepare(rid, "t")
            self.assertEqual(self.sessions.requests[rid].state_handle, candidate)
            self.sessions.advance(rid, 2)
            self.assertFalse(self.sessions.status("a")["has_memory"])
            self.sessions.fence("a", rid)
        self.assertEqual(self.states.resolve(candidate).content_version, 2)
        with patch.object(
            self.pool, "copy_slot", side_effect=AssertionError("publish copied")
        ):
            self.sessions.publish("a", "t")
        self.assertEqual(self.sessions.sessions["a"], candidate)
        self.assertTrue(self.sessions.status("a")["has_memory"])
        self.assertEqual(
            self.sessions.status("a")["status"], TransactionStatus.PUBLISHED
        )
        with self.assertRaises(SessionError):
            self.states.resolve(self.published)

    def test_query_uses_published_and_session_requests_are_exclusive(self):
        self.sessions.begin("a", "t")
        rid = "memt|a|query|q"
        self.sessions.prepare(rid)
        self.assertEqual(self.sessions.requests[rid].state_handle, self.published)
        with self.assertRaises(SessionError):
            self.sessions.prepare("memt|a|commit:1|c", "t")
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        with self.assertRaises(SessionError):
            self.sessions.set_memory_read("a", False)

    def test_incomplete_or_aborted_receipt_never_publishes(self):
        self.sessions.begin("a", "t")
        rid = "memt|a|commit:2|c"
        self.sessions.prepare(rid, "t")
        with self.assertRaises(RuntimeError):
            self.sessions.advance(rid, 1)
        self.sessions.fence("a")
        self.assertEqual(
            self.sessions.transactions["a"].receipts["c"], ReceiptStatus.ABORTED
        )
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        with self.assertRaises(SessionError):
            self.sessions.prepare(rid, "t")

    def test_publish_checks_base_handle_and_version(self):
        self.sessions.begin("a", "t")
        self.states.materialize(self.published)
        self.states.reset(self.published)
        with self.assertRaisesRegex(SessionError, "version changed"):
            self.sessions.publish("a", "t")
        replacement = self.states.create_empty()
        self.sessions.sessions["a"] = replacement
        with self.assertRaisesRegex(SessionError, "state changed"):
            self.sessions.publish("a", "t")

    def test_abort_and_slot_reuse_leave_published_untouched(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.states.materialize_destination(candidate)
        lease = self.states.resolve(candidate).physical
        self.pool.storage[2][lease.slot_id].fill_(9)
        self.sessions.abort("a", "t")
        self.assertEqual(self.sessions.sessions["a"], self.published)
        self.sessions.create("b")
        self.states.materialize(self.sessions.sessions["b"])
        fresh = self.states.resolve(self.sessions.sessions["b"]).physical
        self.assertEqual(fresh.slot_id, lease.slot_id)
        self.assertGreater(fresh.generation, lease.generation)
        with self.assertRaises(SessionError):
            self.states.resolve(candidate)

    def test_reset_and_close_retries(self):
        self.sessions.begin("a", "t")
        self.sessions.prepare("memt|a|commit:1|c", "t")
        self.sessions.reset("a")
        replacement = self.sessions.sessions["a"]
        self.assertNotEqual(replacement, self.published)
        self.assertEqual(self.states.resolve(replacement).content_version, 0)
        self.assertEqual(self.sessions.published_generations["a"], 1)
        self.assertIsNone(self.states.resolve(replacement).gpu_slot)
        self.assertFalse(self.sessions.status("a")["has_memory"])
        self.assertNotIn("a", self.sessions.transactions)
        self.assertFalse(self.sessions.requests)
        self.sessions.reset("a", close=True)
        self.sessions.reset("a", close=True)
        self.assertEqual(self.pool.free_slots, 5)
        self.assertFalse(self.states.records)

    def test_publish_cleanup_failure_cannot_abort_new_published(self):
        self.states.materialize(self.published)
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        rid = "memt|a|commit:1|c"
        self.sessions.prepare(rid, "t")
        self.sessions.advance(rid, 1)
        self.sessions.fence("a")
        with patch.object(
            self.pool, "zero_slot", side_effect=RuntimeError("zero failed")
        ):
            with self.assertRaises(RuntimeError):
                self.sessions.publish("a", "t")
        self.assertEqual(self.sessions.sessions["a"], candidate)
        self.assertEqual(
            self.sessions.status("a")["status"], TransactionStatus.PUBLISHED
        )
        with self.assertRaises(SessionError):
            self.sessions.abort("a", "t")
        self.states.resolve(candidate)
        self.assertTrue(self.states.inspect(self.published).poisoned)
        self.assertIn(self.published, self.states.reclaimer.retired)
        self.states.reclaimer.poll(raise_errors=True)
        self.assertNotIn(self.published, self.states.records)

    def test_create_registration_failure_reclaims_unpublished_state(self):
        class RejectRegistration(dict):
            def __setitem__(self, key, value):
                raise RuntimeError("registration failed")

        self.sessions.sessions = RejectRegistration(self.sessions.sessions)
        before = self.pool.free_slots
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            self.sessions.create("b")
        self.assertNotIn("b", self.sessions.sessions)
        self.assertNotIn("b", self.sessions.memory_read)
        self.assertEqual(self.pool.free_slots, before)

    def test_begin_rechecks_published_after_candidate_reservation(self):
        create = self.states.create_destination

        def changed(version):
            candidate = create(version)
            self.sessions.published_generations["a"] += 1
            return candidate

        before = self.pool.free_slots
        with patch.object(self.states, "create_destination", changed):
            with self.assertRaisesRegex(SessionError, "changed while beginning"):
                self.sessions.begin("a", "t")
        self.assertNotIn("a", self.sessions.transactions)
        self.assertEqual(self.pool.free_slots, before)
        self.states.resolve(self.published)

    def test_reset_allocation_failure_preserves_published_and_transaction(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        with patch.object(
            self.states, "create_empty", side_effect=RuntimeError("reserve failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "reserve failed"):
                self.sessions.reset("a")
        self.assertEqual(self.sessions.sessions["a"], self.published)
        self.assertEqual(self.sessions.transactions["a"].candidate, candidate)
        self.states.resolve(self.published)

    def test_reset_cleanup_failure_preserves_new_empty_published(self):
        for tensor in self.pool.storage.values():
            tensor[slot(self.sessions, self.published)].fill_(9)
        self.states.mark_commit_applied(self.published)
        with patch.object(
            self.pool, "zero_slot", side_effect=RuntimeError("cleanup failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                self.sessions.reset("a")
        replacement = self.sessions.sessions["a"]
        self.assertNotEqual(replacement, self.published)
        self.assertFalse(self.sessions.status("a")["has_memory"])
        self.assertIn(self.published, self.states.reclaimer.retired)
        self.states.reclaimer.poll(raise_errors=True)
        self.assertNotIn(self.published, self.states.records)

    def test_applied_receipt_prepare_retry_never_reapplies_write(self):
        self.sessions.begin("a", "t")
        rid = "memt|a|commit:2|first"
        self.sessions.prepare(rid, "t", receipt="public")
        self.sessions.prepare(rid, "t", receipt="public")
        self.sessions.advance(rid, 2)
        self.sessions.fence("a")
        retry = "memt|a|commit:2|retry"
        self.sessions.prepare(retry, "t", receipt="public")
        self.assertTrue(self.sessions.requests[retry].complete)
        candidate = self.sessions.transactions["a"].candidate
        self.assertEqual(self.states.resolve(candidate).content_version, 1)
        self.sessions.fence("a")
        self.sessions.publish("a", "t")
        self.sessions.publish("a", "t")
        self.assertEqual(self.sessions.published_generations["a"], 1)

    def test_repeated_abort_keeps_new_transaction_and_published(self):
        self.sessions.begin("a", "t")
        self.sessions.abort("a", "t")
        self.sessions.abort("a", "t")
        self.assertEqual(self.sessions.sessions["a"], self.published)

    def test_close_failure_keeps_closing_tombstone_and_retries(self):
        self.states.materialize(self.published)
        before = self.pool.free_slots
        with patch.object(
            self.pool, "zero_slot", side_effect=RuntimeError("cleanup failed")
        ):
            with self.assertRaisesRegex(SessionError, "cleanup failed"):
                self.sessions.reset("a", close=True)
        self.assertIn("a", self.sessions.sessions)
        self.assertIn("a", self.sessions.closing)
        self.assertIn(self.published, self.states.reclaimer.retired)
        self.assertEqual(self.pool.free_slots, before)
        self.sessions.reset("a", close=True)
        self.assertNotIn("a", self.sessions.sessions)
        self.assertNotIn("a", self.sessions.closing)
        self.assertFalse(self.states.records)
        self.assertEqual(self.pool.free_slots, before + 1)

    def test_create_cleanup_failure_preserves_original_error(self):
        class RejectRegistration(dict):
            def __setitem__(self, key, value):
                raise RuntimeError("registration failed")

        before = set(self.states.records)
        self.sessions.sessions = RejectRegistration(self.sessions.sessions)
        with patch.object(
            self.states.reclaimer, "retire", side_effect=RuntimeError("cleanup failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "registration failed") as raised:
                self.sessions.create("b")
        self.assertTrue(
            any("cleanup failed" in note for note in raised.exception.__notes__)
        )
        self.assertNotIn("b", self.sessions.sessions)
        for handle in set(self.states.records) - before:
            self.states.reclaimer.retire(handle)

    def test_begin_rejects_active_request(self):
        rid = "memt|a|query|q"
        self.sessions.prepare(rid)
        with self.assertRaisesRegex(SessionError, "active request"):
            self.sessions.begin("a", "t")
        self.assertNotIn("a", self.sessions.transactions)
        self.sessions.fence("a")
        self.states.resolve(self.published)

    def test_session_recreation_rejects_prior_incarnation(self):
        old = self.sessions.incarnations["a"]
        self.sessions.reset("a", close=True)
        self.sessions.create("a")
        with self.assertRaisesRegex(SessionError, "incarnation"):
            self.sessions.validate_incarnation("a", old)
        self.sessions.validate_incarnation("a", self.sessions.incarnations["a"])

    def test_reused_transaction_id_does_not_reuse_terminal_receipt(self):
        self.sessions.begin("a", "t")
        self.sessions.abort("a", "t")
        self.sessions.begin("a", "t")
        self.assertNotIn("a", self.sessions.latest)
        self.sessions.abort("a", "t")
        self.assertNotIn("a", self.sessions.transactions)
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.states.mark_commit_applied(candidate)
        self.sessions.publish("a", "t")
        published = self.sessions.sessions["a"]
        self.sessions.begin("a", "t")
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        self.assertEqual(self.sessions.sessions["a"], published)
        self.sessions.abort("a", "t")
