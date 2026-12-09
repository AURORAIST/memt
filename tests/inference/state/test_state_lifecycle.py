"""Host lifecycle stays logical while the small GPU cache rotates real states."""

from unittest.mock import patch

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.residency.types import ResidencyRequest
from memt_stack.inference.runtime.state.types import OperationKind, ResidencyStatus
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.state_lifecycle_fixtures import HostLifecycleTestCase


class HostLifecycleTests(HostLifecycleTestCase):
    def test_four_sessions_share_two_gpu_slots_without_test_seeded_records(self):
        for name, value in zip("abcd", (1, 2, 3, 4), strict=True):
            handle = self.create(name, value)
            self.assertEqual(
                residency_status(self.registry.resolve(handle)),
                ResidencyStatus.HOST_ONLY,
            )
        self.assertEqual(self.gpu.free_slots, 2)
        for names, expected in (
            (["a", "b"], [2, 3]),
            (["c", "d"], [4, 5]),
            (["b", "a"], [3, 2]),
        ):
            for output in self.forward(names).values():
                torch.testing.assert_close(
                    output[:, 0],
                    torch.tensor(expected, dtype=torch.float32),
                    rtol=0,
                    atol=0,
                )
        self.assertEqual(len(self.registry.records), 4)

    def test_dirty_publish_clone_abort_reset_and_close(self):
        self.create("a", 3)
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.forward(["a"], commit=True)
        self.assertNotEqual(
            self.registry.inspect(candidate).gpu_version,
            self.registry.inspect(candidate).host_version,
        )
        self.sessions.publish("a", "t")
        self.sessions.create("b", source="a")
        clone = self.registry.resolve(self.sessions.sessions["b"])
        self.assertIsNone(clone.gpu_slot)
        for tensor in self.host.storage.values():
            self.assertTrue(torch.all(tensor[clone.host_slot.slot_id] == 5))
        self.sessions.begin("a", "discard")
        self.forward(["a"], commit=True)
        self.sessions.abort("a", "discard")
        for output in self.forward(["a", "b"]).values():
            self.assertTrue(torch.all(output == 6))
        self.sessions.reset("a")
        record = self.registry.resolve(self.sessions.sessions["a"])
        self.assertIsNone(record.host_slot)
        self.assertIsNone(record.gpu_slot)
        for output in self.forward(["a"]).values():
            self.assertTrue(torch.all(output == 1))
        for name in ("a", "b"):
            self.sessions.reset(name, close=True)
            self.sessions.reset(name, close=True)
        self.assertEqual((self.host.free_slots, self.gpu.free_slots), (6, 2))

    def test_host_write_token_excludes_gpu_execution_and_rejects_gpu_ack(self):
        handle = self.create("a", 3)
        lease = self.runtime.residency.acquire([ResidencyRequest(handle)])
        with self.assertRaises(SessionError):
            self.registry.begin_import(handle)
        self.runtime.residency.cancel(lease)
        operation = self.registry.begin_import(handle)
        self.assertEqual(operation.kind, OperationKind.HOST_WRITE)
        self.assertEqual(
            residency_status(self.registry.inspect(handle)),
            ResidencyStatus.HOST_WRITE_PENDING,
        )
        with self.assertRaises(SessionError):
            self.registry.begin_write(handle)
        self.registry.fail_write(handle, operation)
        self.assertTrue(self.registry.inspect(handle).poisoned)
        with self.assertRaises(SessionError):
            self.registry.mark_imported(handle, has_memory=True, operation=operation)
        self.sessions.reset("a", close=True)

    def test_partial_reclamation_detaches_returned_gpu_and_retries_remaining_host(self):
        handle = self.create("a", 3)
        self.forward(["a"])
        old_gpu = self.registry.inspect(handle).gpu_slot
        old_host = self.registry.inspect(handle).host_slot
        with patch.object(
            self.host, "zero_slot", side_effect=RuntimeError("Host zero failed")
        ):
            with self.assertRaisesRegex(SessionError, "Host zero"):
                self.sessions.reset("a", close=True)
        record = self.registry.inspect(handle)
        self.assertIsNone(record.gpu_slot)
        self.assertIsNone(record.gpu_version)
        self.assertTrue(record.poisoned)
        self.assertEqual(record.host_slot, old_host)
        with self.assertRaises(SessionError):
            self.gpu.validate_slot(old_gpu)
        self.sessions.reset("a", close=True)
        self.assertEqual((self.host.free_slots, self.gpu.free_slots), (6, 2))

    def test_failed_clone_cleanup_and_publish_retirement_are_retryable(self):
        handle = self.create("a", 3)
        with patch(
            "memt_stack.inference.runtime.state.storage.copy_host_to_host",
            side_effect=RuntimeError("clone failed"),
        ):
            with patch.object(
                self.host, "zero_slot", side_effect=RuntimeError("cleanup failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "clone failed"):
                    self.sessions.create("b", source="a")
        self.assertNotIn("b", self.sessions.sessions)
        self.assertEqual(len(self.registry.reclaimer.retired), 1)
        self.registry.reclaimer.poll(raise_errors=True)
        self.assertEqual(list(self.registry.records), [handle])
        self.sessions.begin("a", "t")
        self.forward(["a"], commit=True)
        with patch.object(
            self.host, "zero_slot", side_effect=RuntimeError("retirement failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "retirement failed"):
                self.sessions.publish("a", "t")
        self.assertNotEqual(self.sessions.sessions["a"], handle)
        self.assertIn(handle, self.registry.reclaimer.retired)
        self.registry.reclaimer.poll(raise_errors=True)
        self.assertNotIn(handle, self.registry.records)
        self.assertFalse(self.registry.reclaimer.retired)

    def test_normal_shutdown_restores_both_pools_and_can_be_repeated(self):
        for cycle in range(3):
            for name in "abcd":
                self.create(name, cycle + 1)
            self.forward(["a", "b"])
            self.sessions.begin("c", "t")
            self.forward(["c"], commit=True)
            self.runtime.close()
            self.assertEqual((self.host.free_slots, self.gpu.free_slots), (6, 2))
            self.assertFalse(self.registry.records)
            # close ends the engine lifetime; a new runtime owns a new engine.
            if cycle < 2:
                from memt_stack.inference.runtime.execution.executor import MemoryRuntime

                self.runtime = MemoryRuntime(self.gpu, host_pool=self.host)
                self.sessions = self.runtime.worker_sessions
                self.registry = self.sessions.states
