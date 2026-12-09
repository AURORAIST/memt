"""Forward admission and completion fences on the production runtime path."""

import unittest
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.residency.events import ImmediateCompletion
from tests.inference.fixtures.residency_fixtures import ControlledCompletion
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_fixtures import execution_pool as pool


class RuntimeResidencyTests(unittest.TestCase):
    def setUp(self):
        self.runtime = MemoryRuntime(pool())
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")
        self.handle = self.sessions.sessions["a"]
        self.rid = "memt|a|query|q"
        self.sessions.prepare(self.rid)
        self.addCleanup(self.runtime.residency.close)

    def forward(self, success):
        self.runtime.begin(batch([self.rid]))
        if success:
            for layer in self.runtime.pool.storage:
                self.runtime.run_layer(
                    layer, torch.ones(1, 2), torch.empty(1, 2), Compute()
                )
        self.runtime.finish(success)

    def test_success_and_failure_retain_pins_until_completion(self):
        for success in (True, False):
            with self.subTest(success=success):
                completion = ControlledCompletion()
                with patch(
                    "memt_stack.inference.runtime.execution.executor.record_completion",
                    return_value=completion,
                ):
                    self.forward(success)
                self.assertIsNone(self.runtime.plan)
                self.assertTrue(self.runtime.residency.pins.pinned(self.handle))
                with self.assertRaises(SessionError):
                    self.sessions.states.release(self.handle)
                completion.ready = True
                self.runtime.residency.poll()
                self.assertFalse(self.runtime.residency.pins.pinned(self.handle))

    def test_failed_completion_record_cannot_release_storage(self):
        self.runtime.begin(batch([self.rid]))
        lease = self.runtime._residency_lease
        with patch(
            "memt_stack.inference.runtime.execution.executor.record_completion",
            side_effect=RuntimeError("event record failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "event record failed"):
                self.runtime.finish(False)
        self.assertIsNone(self.runtime.plan)
        self.assertTrue(self.runtime.residency.pins.pinned(self.handle))
        with self.assertRaises(SessionError):
            self.sessions.states.reset(self.handle)
        # CPU fixture has no queued device work; explicitly confirm completion.
        self.runtime.residency.release(lease, ImmediateCompletion())

    def test_begin_validation_failure_rolls_back_all_execution_pins(self):
        self.sessions.fence("a")
        self.sessions.begin("a", "t")
        rid = "memt|a|commit:2|c"
        self.sessions.prepare(rid, "t")
        candidate = self.sessions.transactions["a"].candidate
        with patch.object(
            self.sessions,
            "validate_advance",
            side_effect=RuntimeError("invalid receipt"),
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid receipt"):
                self.runtime.begin(batch([rid], [2]))
        self.assertIsNone(self.runtime.plan)
        self.assertFalse(self.runtime.residency.pins._active)
        self.assertIsNone(self.sessions.states.inspect(candidate).pending)
        self.sessions.abort("a", "t")

    def test_retired_only_step_needs_no_execution_event(self):
        with patch(
            "memt_stack.inference.runtime.execution.executor.record_completion"
        ) as record:
            self.runtime.begin(batch(["retired"]))
            self.runtime.finish(True)
            record.assert_not_called()
        self.assertFalse(self.runtime.residency.pins._active)
