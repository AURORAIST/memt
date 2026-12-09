"""Native graceful cleanup drains MemT first and preserves native cleanup on errors."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.server.shutdown import install_state_shutdown
from tests.inference.fixtures.state_fixtures import execution_pool as pool


class StateShutdownTests(unittest.TestCase):
    def setUp(self):
        self.runtime = MemoryRuntime(pool())
        self.runtime.worker_sessions.create("a")
        self.runtime.worker_sessions.begin("a", "t")
        self.addCleanup(self.runtime.close)

        class Scheduler:
            def release_host_resources(scheduler):
                scheduler.native_cleanup()

        self.scheduler_class = Scheduler
        self.scheduler = Scheduler()
        self.scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(memt_runtime=self.runtime)
            )
        )
        self.scheduler.forward_stream = Mock()
        self.scheduler.native_cleanup = Mock()

    def test_native_shutdown_closes_open_sessions_and_installs_once(self):
        install_state_shutdown(self.scheduler_class)
        installed = self.scheduler_class.release_host_resources
        install_state_shutdown(self.scheduler_class)
        self.assertIs(self.scheduler_class.release_host_resources, installed)
        self.scheduler.release_host_resources()
        self.scheduler.forward_stream.synchronize.assert_called_once()
        self.scheduler.native_cleanup.assert_called_once()
        self.assertFalse(self.runtime.worker_sessions.states.records)
        self.assertEqual(self.runtime.pool.free_slots, self.runtime.pool.capacity)

    def test_failed_memt_cleanup_retains_owners_and_runs_native_cleanup(self):
        install_state_shutdown(self.scheduler_class)
        with patch.object(
            self.runtime.residency,
            "drain",
            side_effect=RuntimeError("unconfirmed execution"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unconfirmed execution"):
                self.scheduler.release_host_resources()
        self.scheduler.native_cleanup.assert_called_once()
        self.assertEqual(len(self.runtime.worker_sessions.states.records), 2)
