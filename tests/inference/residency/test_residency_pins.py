"""Physical execution pins outlive Python return and enforce writer exclusion."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.residency.events import ImmediateCompletion
from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.residency.pins import UNCONFIRMED_RESIDENCY
from memt_stack.inference.runtime.residency.types import ResidencyNotReady, ResidencyRequest
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.registry import StateRegistry
from tests.inference.fixtures.residency_fixtures import ControlledCompletion


class ResidencyPinTests(unittest.TestCase):
    def setUp(self):
        self.pool = StatePool(
            {0: (1, 1, 2, 2)},
            max_sessions_per_rank=4,
            max_inflight_commits_per_rank=1,
            gpu_slots=2,
            device="cpu",
        )
        self.registry = StateRegistry(self.pool)
        self.manager = MemoryResidencyManager(self.registry)
        self.first, self.second = (
            self.registry.create_empty(),
            self.registry.create_empty(),
        )
        self.addCleanup(self.manager.close)

    def test_capacity_is_separate_from_logical_session_limits(self):
        self.assertEqual(
            (self.pool.max_sessions, self.pool.max_commits, self.pool.capacity),
            (4, 1, 2),
        )
        with self.assertRaises(CapacityError):
            self.registry.create_empty()

    def test_readers_share_but_writers_and_physical_mutation_wait_for_events(self):
        a = self.manager.acquire([ResidencyRequest(self.first)])
        b = self.manager.acquire([ResidencyRequest(self.first)])
        physical = a.states[0].physical
        for action in (
            lambda: self.pool.zero_slot(physical),
            lambda: self.pool.return_slot(physical),
            lambda: self.registry.begin_write(self.first),
        ):
            with self.assertRaises(SessionError):
                action()
        event = ControlledCompletion()
        self.manager.release(a, event)
        self.manager.release(b, event)
        self.assertIsNone(
            self.manager.try_acquire([ResidencyRequest(self.first, write=True)])
        )
        event.ready = True
        self.manager.poll()
        writer = self.manager.acquire([ResidencyRequest(self.first, write=True)])
        operation = self.registry.begin_write(self.first, owner=writer.owner)
        self.registry.mark_commit_applied(self.first, operation=operation)
        self.manager.release(writer, ImmediateCompletion())
        self.assertEqual(self.registry.resolve(self.first).gpu_version, 1)

    def test_deduplication_preserves_first_request_order(self):
        lease = self.manager.acquire(
            [
                ResidencyRequest(self.second),
                ResidencyRequest(self.first),
                ResidencyRequest(self.second),
            ]
        )
        self.assertEqual([x.handle for x in lease.states], [self.second, self.first])
        self.manager.cancel(lease)
        with self.assertRaises(ValueError):
            self.manager.try_acquire(
                [ResidencyRequest(self.first), ResidencyRequest(self.first, write=True)]
            )

    def test_unknown_duplicate_and_cancelled_leases_are_rejected(self):
        lease = self.manager.acquire([ResidencyRequest(self.first)])
        with self.assertRaises(SessionError):
            self.manager.release(replace(lease), ImmediateCompletion())
        event = ControlledCompletion()
        self.manager.release(lease, event)
        with self.assertRaises(SessionError):
            self.manager.release(lease, event)
        with self.assertRaises(SessionError):
            self.manager.cancel(lease)
        event.ready = True
        self.manager.poll()
        with self.assertRaises(SessionError):
            self.manager.release(lease, event)

    def test_completion_query_failure_never_unpins(self):
        lease = self.manager.acquire([ResidencyRequest(self.first)])
        event = ControlledCompletion(query_error=True)
        with self.assertRaises(RuntimeError):
            self.manager.release(lease, event)
        with self.assertRaises(SessionError):
            self.pool.return_slot(lease.states[0].physical)
        event.query_error = False
        event.ready = True
        self.manager.poll()
        self.pool.validate_access(lease.states[0].physical)

    def test_blocking_acquire_waits_on_known_completions_only(self):
        first = self.manager.acquire([ResidencyRequest(self.first, write=True)])
        self.manager.release(first, ControlledCompletion())
        second = self.manager.acquire([ResidencyRequest(self.first)])
        with self.assertRaises(ResidencyNotReady):
            self.manager.acquire([ResidencyRequest(self.first, write=True)])
        self.manager.cancel(second)

    def test_graph_pin_is_read_only_and_requires_explicit_release(self):
        lease = self.manager.acquire([ResidencyRequest(self.first)], graph=True)
        self.assertTrue(lease.graph)
        self.assertTrue(self.manager.pins.pinned(self.first))
        self.assertIsNone(
            self.manager.try_acquire([ResidencyRequest(self.first, write=True)])
        )
        with self.assertRaises(ValueError):
            self.manager.try_acquire(
                [ResidencyRequest(self.second, write=True)], graph=True
            )
        self.manager.release(lease, ImmediateCompletion())

    def test_pin_allocation_failure_rolls_back_physical_guards(self):
        original = self.pool.pin_slot

        def pin(physical, owner):
            if physical.slot_id == 1:
                raise RuntimeError("second pin failed")
            original(physical, owner)

        with patch.object(self.pool, "pin_slot", side_effect=pin):
            with self.assertRaises(RuntimeError):
                self.manager.acquire(
                    [ResidencyRequest(self.first), ResidencyRequest(self.second)]
                )
        for handle in (self.first, self.second):
            self.pool.validate_access(self.registry.resolve(handle).physical)

    def test_released_logical_states_do_not_accumulate_lru_metadata(self):
        lease = self.manager.acquire([ResidencyRequest(self.first)])
        self.manager.cancel(lease)
        self.registry.release(self.first)
        self.registry.release(self.second)
        self.manager.poll()
        self.assertFalse(self.manager._access)

    def test_abandoned_unconfirmed_completion_retains_pool_and_guards(self):
        lease = self.manager.acquire([ResidencyRequest(self.first)])
        event = ControlledCompletion(wait_error=True)
        self.manager.release(lease, event)
        pins = self.manager.pins
        pins.__del__()
        self.assertIs(UNCONFIRMED_RESIDENCY[pins._identity][0], self.pool)
        self.assertIs(UNCONFIRMED_RESIDENCY[pins._identity][1][0], lease)
        with self.assertRaises(SessionError):
            self.pool.return_slot(lease.states[0].physical)
        event.wait_error = False
        pins.drain()
        UNCONFIRMED_RESIDENCY.pop(pins._identity)
