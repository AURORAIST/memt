"""Payload-independent allocation, generation and host/device type separation."""

import unittest

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.state.slots import SlotAllocator
from memt_stack.inference.runtime.state.types import PhysicalHostSlotLease, PhysicalSlotLease


class SlotAllocatorTests(unittest.TestCase):
    def test_capacity_order_reuse_and_generation_for_both_kinds(self):
        for lease_type in (PhysicalSlotLease, PhysicalHostSlotLease):
            with self.subTest(kind=lease_type):
                allocator = SlotAllocator(2, lease_type=lease_type)
                first, second = allocator.take_slot(), allocator.take_slot()
                self.assertEqual((first.slot_id, second.slot_id), (0, 1))
                with self.assertRaises(CapacityError):
                    allocator.take_slot()
                allocator.return_slot(first)
                with self.assertRaises(SessionError):
                    allocator.return_slot(first)
                fresh = allocator.take_slot()
                self.assertEqual(fresh.slot_id, first.slot_id)
                self.assertEqual(fresh.generation, first.generation + 1)
                with self.assertRaises(SessionError):
                    allocator.validate_slot(first)
                allocator.validate_slot(second)
                allocator.validate_slot(fresh)

    def test_host_and_gpu_leases_cannot_be_interchanged(self):
        gpu = SlotAllocator(1, lease_type=PhysicalSlotLease)
        host = SlotAllocator(1, lease_type=PhysicalHostSlotLease)
        gpu_lease, host_lease = gpu.take_slot(), host.take_slot()
        self.assertEqual(
            (gpu_lease.slot_id, gpu_lease.generation),
            (host_lease.slot_id, host_lease.generation),
        )
        for allocator, wrong in ((gpu, host_lease), (host, gpu_lease)):
            for operation in (allocator.validate_slot, allocator.return_slot):
                with self.assertRaises(SessionError):
                    operation(wrong)
            self.assertEqual(allocator.free_slots, 0)

    def test_invalid_configuration_and_forged_lease_values(self):
        for capacity in (0, -1, True, 1.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                SlotAllocator(capacity, lease_type=PhysicalSlotLease)
        with self.assertRaises(ValueError):
            SlotAllocator(1, lease_type=int)
        allocator = SlotAllocator(1, lease_type=PhysicalSlotLease)
        allocator.take_slot()
        for lease in (
            0,
            None,
            PhysicalSlotLease(-1, 1),
            PhysicalSlotLease(True, 1),
            PhysicalSlotLease(0, True),
            PhysicalSlotLease(0, 2),
        ):
            with self.subTest(lease=lease), self.assertRaises(SessionError):
                allocator.validate_slot(lease)

    def test_transfer_guard_blocks_access_release_and_reallocation(self):
        for lease_type in (PhysicalSlotLease, PhysicalHostSlotLease):
            allocator = SlotAllocator(1, lease_type=lease_type)
            lease = allocator.take_slot()
            owner = object()
            allocator.acquire_transfer(lease, owner)
            allocator.validate_slot(lease)
            allocator.validate_access(lease, owner=owner)
            for action in (
                lambda: allocator.validate_access(lease),
                lambda: allocator.return_slot(lease),
                lambda: allocator.acquire_transfer(lease, object()),
                lambda: allocator.release_transfer(lease, object()),
            ):
                with self.assertRaises(SessionError):
                    action()
            self.assertEqual(allocator.free_slots, 0)
            allocator.release_transfer(lease, owner)
            with self.assertRaises(SessionError):
                allocator.release_transfer(lease, owner)
            allocator.return_slot(lease)
            fresh = allocator.take_slot()
            self.assertGreater(fresh.generation, lease.generation)
            with self.assertRaises(SessionError):
                allocator.release_transfer(lease, owner)
