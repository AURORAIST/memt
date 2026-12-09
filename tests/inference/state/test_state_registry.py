"""Logical registry ownership, cloning and failure cleanup."""

import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import (
    SessionError,
)
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from memt_stack.inference.runtime.state.types import StateHandle
from tests.inference.fixtures.state_fixtures import pool, slot


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.pool = pool()
        self.sessions = WorkerSessions(self.pool)
        self.states = self.sessions.states

    def test_handles_never_reused_and_are_immutable(self):
        first = self.states.create_empty()
        lease = self.states.resolve(first).physical
        self.states.release(first)
        second = self.states.create_empty()
        self.assertGreater(second.state_id, first.state_id)
        self.assertEqual(self.states.resolve(second).physical.slot_id, lease.slot_id)
        with self.assertRaises(FrozenInstanceError):
            second.state_id = 1
        for old in (first, StateHandle(1000)):
            with self.subTest(handle=old), self.assertRaises(SessionError):
                self.states.resolve(old)
        with self.assertRaises(SessionError):
            self.states.release(first)

    def test_registry_validates_physical_generation(self):
        handle = self.states.create_empty()
        record = self.states.resolve(handle)
        self.pool.return_slot(record.physical)
        self.pool.take_slot()
        with self.assertRaises(SessionError):
            self.states.resolve(handle)

    def test_clone_and_reset_content_metadata(self):
        first = self.states.create_empty()
        for storage in self.pool.storage.values():
            storage[slot(self.sessions, first)].fill_(3)
        self.states.mark_commit_applied(first)
        clone = self.states.clone(first)
        self.assertNotEqual(first, clone)
        self.assertNotEqual(slot(self.sessions, first), slot(self.sessions, clone))
        self.assertEqual(self.states.resolve(clone).content_version, 1)
        self.assertTrue(self.states.resolve(clone).has_memory)
        self.states.reset(clone)
        self.assertEqual(self.states.resolve(clone).content_version, 2)
        self.assertFalse(self.states.resolve(clone).has_memory)
        for storage in self.pool.storage.values():
            torch.testing.assert_close(
                storage[slot(self.sessions, first)], torch.full((1, 1, 2, 2), 3.0)
            )
            self.assertEqual(
                torch.count_nonzero(storage[slot(self.sessions, clone)]), 0
            )

    def test_clone_failure_does_not_leak_allocation(self):
        handle = self.states.create_empty()
        with patch.object(
            self.pool, "copy_slot", side_effect=RuntimeError("copy failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                self.states.clone(handle)
        self.assertEqual(self.pool.free_slots, 4)
        self.assertEqual(list(self.states.records), [handle])

    def test_failed_release_keeps_ownership_and_slot_out_of_free_list(self):
        handle = self.states.create_empty()
        with patch.object(
            self.pool, "zero_slot", side_effect=RuntimeError("zero failed")
        ):
            with self.assertRaises(RuntimeError):
                self.states.release(handle)
        self.assertEqual(self.pool.free_slots, 4)
        self.assertTrue(self.states.inspect(handle).poisoned)
        with self.assertRaises(SessionError):
            self.states.resolve(handle)
        self.states.release(handle)
        self.assertEqual(self.pool.free_slots, 5)
