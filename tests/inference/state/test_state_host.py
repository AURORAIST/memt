"""Pinned host bundle storage, generation checks and allocation failure cleanup."""

import gc
import unittest
import weakref
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.types import PhysicalSlotLease
from tests.inference.fixtures.state_host_fixtures import SHAPES, PinnedHardwareTestCase, host_pool


class HostPreflightTests(unittest.TestCase):
    def test_budget_and_geometry_fail_before_allocation(self):
        with patch(
            "memt_stack.inference.runtime.state.host.torch.zeros",
            side_effect=AssertionError("unexpected allocation"),
        ):
            with self.assertRaises(CapacityError):
                HostStatePool(SHAPES, config=HostPoolConfig(3, 1))
            with self.assertRaises(ValueError):
                HostStatePool({2: (0,)}, config=HostPoolConfig(3, 1))


class HostPoolTests(PinnedHardwareTestCase):
    def test_real_pageable_layout_and_bounded_staging(self):
        pool = host_pool()
        self.assertEqual(pool.nbytes, (30 + 14) * 4 * 3)
        self.assertEqual(pool.budget.requested_bytes, pool.nbytes)
        for layer, tensor in pool.storage.items():
            self.assertEqual(tensor.shape, (3, *SHAPES[layer]))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, "cpu")
            self.assertFalse(tensor.is_pinned())
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(torch.count_nonzero(tensor), 0)
        self.assertIsNotNone(pool.staging)
        self.assertTrue(pool.staging.is_pinned())
        self.assertLessEqual(pool.staging_nbytes, pool.config.max_bytes)
        leases = [pool.take_slot() for _ in range(3)]
        self.assertEqual([x.slot_id for x in leases], [0, 1, 2])
        with self.assertRaises(CapacityError):
            pool.take_slot()

    def test_zero_release_and_generation_across_all_layers(self):
        pool = host_pool(1)
        first = pool.take_slot()
        for tensor in pool.storage.values():
            tensor[first.slot_id].fill_(7)
        with self.assertRaises(SessionError):
            pool.return_slot(PhysicalSlotLease(first.slot_id, first.generation))
        pool.return_slot(first)
        with self.assertRaises(SessionError):
            pool.return_slot(first)
        new = pool.take_slot()
        self.assertEqual(new.slot_id, first.slot_id)
        self.assertGreater(new.generation, first.generation)
        with self.assertRaises(SessionError):
            pool.validate_slot(first)
        for tensor in pool.storage.values():
            self.assertEqual(torch.count_nonzero(tensor[new.slot_id]), 0)

    def test_failed_zero_retains_allocation(self):
        pool = host_pool(1)
        lease = pool.take_slot()
        with patch.object(pool, "zero_slot", side_effect=RuntimeError("zero failed")):
            with self.assertRaises(RuntimeError):
                pool.return_slot(lease)
        pool.validate_slot(lease)
        self.assertEqual(pool.free_slots, 0)
        pool.return_slot(lease)
        self.assertEqual(pool.free_slots, 1)

    def test_partial_allocation_failure_releases_tensor_owners(self):
        original = torch.zeros
        references = []

        def allocate(*args, **kwargs):
            if references:
                raise RuntimeError("second layer allocation failed")
            result = original(*args, **kwargs)
            references.append(weakref.ref(result))
            return result

        with patch("memt_stack.inference.runtime.state.host.torch.zeros", side_effect=allocate):
            with self.assertRaisesRegex(RuntimeError, "second layer"):
                host_pool()
        gc.collect()
        self.assertIsNone(references[0]())

    def test_pinned_backing_is_rejected(self):
        original = torch.zeros

        def pinned(*args, **kwargs):
            kwargs["pin_memory"] = True
            return original(*args, **kwargs)

        with patch("memt_stack.inference.runtime.state.host.torch.zeros", side_effect=pinned):
            with self.assertRaisesRegex(RuntimeError, "pageable"):
                host_pool()
