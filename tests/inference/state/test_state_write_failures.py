"""Forward write barriers, partial failures and candidate-only poisoning."""

import unittest
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import ReceiptStatus, SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.types import ResidencyStatus
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_fixtures import execution_pool as pool


class StateWriteFailureTests(unittest.TestCase):
    def setUp(self):
        self.runtime = MemoryRuntime(pool())
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")

    def prepare(self, name, nonce="c"):
        if name not in self.sessions.sessions:
            self.sessions.create(name)
        self.sessions.begin(name, "t")
        rid = f"memt|{name}|commit:1|{nonce}"
        self.sessions.prepare(rid, "t")
        return rid, self.sessions.transactions[name].candidate

    def test_unconfirmed_writer_event_cannot_acknowledge_a_receipt(self):
        rid, candidate = self.prepare("a")
        self.runtime.begin(batch([rid]))
        for layer in self.runtime.pool.storage:
            self.runtime.run_layer(
                layer, torch.ones(1, 2), torch.empty(1, 2), Compute()
            )
        with patch(
            "memt_stack.inference.runtime.execution.executor.record_completion"
        ) as record:
            event = record.return_value
            event.synchronize.side_effect = RuntimeError("completion unavailable")
            event.query.return_value = False
            with self.assertRaisesRegex(RuntimeError, "completion unavailable"):
                self.runtime.finish(True)
            self.assertTrue(self.runtime.residency.pins.pinned(candidate))
            self.assertEqual(
                self.sessions.status("a")["receipts"]["c"], ReceiptStatus.PENDING
            )
            self.assertTrue(self.sessions.states.inspect(candidate).poisoned)
            event.query.return_value = True
            self.runtime.residency.poll()
        self.runtime.close()

    def test_partial_layer_failure_blocks_candidate_but_preserves_published(self):
        rid, candidate = self.prepare("a")
        published = self.sessions.sessions["a"]
        self.sessions.states.materialize(published)
        published_slot = self.sessions.states.resolve(published).physical.slot_id
        self.runtime.begin(batch([rid]))
        self.assertEqual(
            residency_status(self.sessions.states.inspect(candidate)),
            ResidencyStatus.GPU_WRITE_PENDING,
        )
        with self.assertRaises(SessionError):
            self.sessions.states.release(candidate)
        self.runtime.run_layer(2, torch.ones(1, 2), torch.empty(1, 2), Compute())
        self.runtime.finish(False)
        record = self.sessions.states.inspect(candidate)
        self.assertEqual(residency_status(record), ResidencyStatus.POISONED)
        self.assertEqual(record.content_version, 0)
        self.assertIsNone(record.gpu_version)
        for action in (
            lambda: self.sessions.states.clone(candidate),
            lambda: self.sessions.states.mark_imported(candidate, has_memory=True),
            lambda: self.sessions.states.mark_commit_applied(candidate),
            lambda: self.sessions.states.begin_write(candidate),
        ):
            with self.assertRaises(SessionError):
                action()
        for layer in self.runtime.pool.storage:
            self.assertEqual(torch.count_nonzero(self.runtime.pool.read_layer(published_slot, layer)), 0)
        self.assertFalse(self.sessions.status("a")["has_memory"])
        lease = record.gpu_slot
        self.sessions.fence("a")
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        self.sessions.abort("a", "t")
        with self.assertRaises(SessionError):
            self.runtime.pool.validate_slot(lease)
        self.assertEqual(self.sessions.sessions["a"], published)
        self.assertFalse(self.runtime._write_operations)

    def test_begin_failure_cancels_all_unlaunched_writes(self):
        rid_a, handle_a = self.prepare("a")
        rid_b, handle_b = self.prepare("b")
        original = self.sessions.states.begin_write

        def begin(handle, **kwargs):
            if handle == handle_b:
                raise RuntimeError("second begin failed")
            return original(handle, **kwargs)

        with patch.object(self.sessions.states, "begin_write", side_effect=begin):
            with self.assertRaisesRegex(RuntimeError, "second begin"):
                self.runtime.begin(batch([rid_a, rid_b]))
        for handle in (handle_a, handle_b):
            record = self.sessions.states.resolve(handle)
            self.assertEqual(record.content_version, 0)
            self.assertIsNone(record.pending)
            self.assertFalse(record.poisoned)
        self.assertIsNone(self.runtime.plan)
        self.assertFalse(self.runtime._resolved_states)
        self.assertFalse(self.runtime._write_operations)
        self.runtime.begin(batch([rid_a, rid_b]))
        self.runtime.finish(False)

    def test_candidate_identity_is_checked_before_any_write_begins(self):
        rid, candidate = self.prepare("a")
        self.sessions.requests[rid].state_handle = self.sessions.sessions["a"]
        with self.assertRaises(SessionError):
            self.runtime.begin(batch([rid]))
        self.assertIsNone(self.sessions.states.resolve(candidate).pending)
        self.assertIsNone(self.runtime.plan)

    def test_all_receipts_are_checked_before_the_first_acknowledgement(self):
        rid_a, handle_a = self.prepare("a")
        rid_b, handle_b = self.prepare("b")
        self.runtime.begin(batch([rid_a, rid_b]))
        for layer in (2, 5):
            self.runtime.run_layer(
                layer, torch.ones(2, 2), torch.empty(2, 2), Compute()
            )
        self.sessions.transactions["b"].receipts["c"] = ReceiptStatus.ABORTED
        with self.assertRaises(SessionError):
            self.runtime.finish(True)
        self.assertEqual(
            self.sessions.transactions["a"].receipts["c"], ReceiptStatus.PENDING
        )
        for handle in (handle_a, handle_b):
            record = self.sessions.states.inspect(handle)
            self.assertTrue(record.poisoned)
            self.assertEqual(record.content_version, 0)

    def test_empty_receipts_cannot_bypass_poisoned_publish_guard(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        operation = self.sessions.states.begin_write(candidate)
        self.sessions.states.fail_write(candidate, operation)
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        self.sessions.reset("a", close=True)
        self.assertEqual(self.runtime.pool.free_slots, 5)

    def test_existing_acknowledgement_cannot_bypass_a_pending_write_token(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        operation = self.sessions.states.begin_write(candidate)
        with self.assertRaises(SessionError):
            self.sessions.states.mark_commit_applied(candidate)
        self.sessions.states.mark_commit_applied(candidate, operation=operation)
        record = self.sessions.states.resolve(candidate)
        self.assertEqual((record.content_version, record.gpu_version), (1, 1))

    def test_reset_failure_invalidates_metadata_without_advancing(self):
        handle = self.sessions.sessions["a"]
        self.sessions.states.materialize(handle)
        with patch.object(
            self.runtime.pool, "zero_slot", side_effect=RuntimeError("zero failed")
        ):
            with self.assertRaises(RuntimeError):
                self.sessions.states.reset(handle)
        record = self.sessions.states.inspect(handle)
        self.assertTrue(record.poisoned)
        self.assertEqual(record.content_version, 0)
        self.assertIsNone(record.gpu_version)
        self.sessions.reset("a", close=True)
