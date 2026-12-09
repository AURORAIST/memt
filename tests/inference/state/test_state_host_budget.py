"""Explicit host budgets and available-memory reserves, without CUDA."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.state.geometry import StateGeometry
from memt_stack.inference.runtime.state.host_budget import (
    HostMemorySnapshot,
    HostPoolConfig,
    observe_host_memory,
    preflight_host_pool,
)


class HostBudgetTests(unittest.TestCase):
    def setUp(self):
        self.geometry = StateGeometry({2: (1, 2, 3, 5), 7: (1, 1, 2, 7)})
        self.required = self.geometry.state_bytes * 3

    def test_exact_budget_and_available_memory_boundary(self):
        config = HostPoolConfig(3, self.required, reserve_bytes=100)
        snapshot = HostMemorySnapshot(self.required + 100, 0, 0)
        result = preflight_host_pool(self.geometry, config, memory=snapshot)
        self.assertEqual(result.requested_bytes, self.required)
        self.assertIs(result.memory, snapshot)
        self.assertEqual(HostPoolConfig(1, 1024).reserve_bytes, 1 << 30)

    def test_explicit_budget_exhaustion_fails_before_memory_observation(self):
        with patch(
            "memt_stack.inference.runtime.state.host_budget.observe_host_memory",
            side_effect=AssertionError("unexpected observation"),
        ):
            with self.assertRaises(CapacityError):
                preflight_host_pool(self.geometry, HostPoolConfig(3, self.required - 1))

    def test_insufficient_available_memory_or_reserve_is_rejected(self):
        for available in (0, self.required - 1, self.required + 99):
            with self.subTest(available=available), self.assertRaises(CapacityError):
                preflight_host_pool(
                    self.geometry,
                    HostPoolConfig(3, self.required, reserve_bytes=100),
                    memory=HostMemorySnapshot(available, -1, -1),
                )

    def test_staging_window_is_bounded_by_the_host_budget(self):
        config = HostPoolConfig(3, self.required, reserve_bytes=100)
        self.assertEqual(config.staging_bytes, (min(64 << 20, self.required) // 4) * 4)
        self.assertEqual(HostPoolConfig(3, 1).staging_bytes, 0)
        self.assertEqual(HostPoolConfig(3, 64, staging_bytes=16).staging_bytes, 16)
        self.assertEqual(HostPoolConfig(3, 64, staging_bytes=0).staging_bytes, 0)
        for staging_bytes in (-4, 6, 128):
            with (
                self.subTest(staging_bytes=staging_bytes),
                self.assertRaises(ValueError),
            ):
                HostPoolConfig(3, 64, staging_bytes=staging_bytes)

    def test_invalid_configuration_values(self):
        for options in (
            dict(capacity=0, max_bytes=10),
            dict(capacity=True, max_bytes=10),
            dict(capacity=1, max_bytes=0),
            dict(capacity=1, max_bytes=1.0),
            dict(capacity=1, max_bytes=10, reserve_bytes=-1),
            dict(capacity=1, max_bytes=10, reserve_bytes=False),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                HostPoolConfig(**options)

    def test_host_memory_observation_reports_memlock_diagnostically(self):
        with (
            patch(
                "psutil.virtual_memory", return_value=SimpleNamespace(available=12345)
            ),
            patch("resource.getrlimit", return_value=(0, 4096)),
        ):
            self.assertEqual(observe_host_memory(), HostMemorySnapshot(12345, 0, 4096))
