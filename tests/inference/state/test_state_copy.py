"""Exact bundle copies, complete prevalidation and ownership on failure."""

from unittest.mock import patch

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.copy import (
    copy_device_to_host,
    copy_host_to_device,
    copy_host_to_host,
)
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.registry import StateRegistry
from memt_stack.inference.runtime.state.types import PhysicalHostSlotLease
from tests.inference.fixtures.state_host_fixtures import SHAPES, PinnedHardwareTestCase, host_pool


class HostCopyTests(PinnedHardwareTestCase):
    def setUp(self):
        self.source, self.destination = host_pool(2), host_pool(3)
        self.source.take_slot()
        self.source_lease = self.source.take_slot()
        self.destination_lease = self.destination.take_slot()
        for layer, tensor in self.source.storage.items():
            tensor[self.source_lease.slot_id].copy_(
                torch.arange(tensor[0].numel()).reshape(tensor[0].shape) / (layer + 1)
            )
        for tensor in self.destination.storage.values():
            tensor[self.destination_lease.slot_id].fill_(-7)

    def test_clone_is_exact_independent_and_preserves_other_slots(self):
        copy_host_to_host(
            self.source, self.source_lease, self.destination, self.destination_lease
        )
        for layer, tensor in self.source.storage.items():
            torch.testing.assert_close(
                self.destination.storage[layer][0], tensor[1], rtol=0, atol=0
            )
            self.assertEqual(
                torch.count_nonzero(self.destination.storage[layer][1:]), 0
            )
        self.destination.zero_slot(self.destination_lease)
        self.assertTrue(torch.count_nonzero(self.source.storage[2][1]) > 0)
        self.source.validate_slot(self.source_lease)
        self.destination.validate_slot(self.destination_lease)

    def test_all_layers_are_validated_before_any_destination_write(self):
        source = self.source.storage[7]
        destination = self.destination.storage[7]
        for side, bad in (
            (self.source, source.to(torch.float16)),
            (self.destination, destination.to(torch.float16)),
            (self.destination, torch.zeros(3, 1)),
            (self.source, source.transpose(-1, -2)),
            (self.destination, torch.zeros_like(destination, pin_memory=True)),
        ):
            original = side.storage[7]
            try:
                side.storage[7] = bad
                with self.assertRaises(ValueError):
                    copy_host_to_host(
                        self.source,
                        self.source_lease,
                        self.destination,
                        self.destination_lease,
                    )
                self.assertTrue(torch.all(self.destination.storage[2][0] == -7))
            finally:
                side.storage[7] = original
        removed = self.destination.storage.pop(7)
        try:
            with self.assertRaises(ValueError):
                copy_host_to_host(
                    self.source,
                    self.source_lease,
                    self.destination,
                    self.destination_lease,
                )
            self.assertTrue(torch.all(self.destination.storage[2][0] == -7))
        finally:
            self.destination.storage[7] = removed

    def test_mismatched_geometry_and_stale_leases_do_not_write(self):
        other = host_pool(1, {2: SHAPES[2], 7: (1, 1, 7, 2)})
        with self.assertRaises(ValueError):
            copy_host_to_host(self.source, self.source_lease, other, other.take_slot())
        self.source.return_slot(self.source_lease)
        self.source.take_slot()
        with self.assertRaises(SessionError):
            copy_host_to_host(
                self.source, self.source_lease, self.destination, self.destination_lease
            )
        self.assertTrue(torch.all(self.destination.storage[2][0] == -7))

    def test_execution_failure_retains_both_leases_and_marks_no_metadata(self):
        original = torch.Tensor.copy_

        def fail_second(tensor, source, **kwargs):
            if tensor.shape == SHAPES[7]:
                raise RuntimeError("copy failure")
            return original(tensor, source, **kwargs)

        with patch.object(torch.Tensor, "copy_", new=fail_second):
            with self.assertRaisesRegex(RuntimeError, "copy failure") as caught:
                copy_host_to_host(
                    self.source,
                    self.source_lease,
                    self.destination,
                    self.destination_lease,
                )
        self.assertIn("unconfirmed", caught.exception.__notes__[0])
        self.source.validate_slot(self.source_lease)
        self.destination.validate_slot(self.destination_lease)
        self.assertEqual(self.destination.free_slots, 2)
        torch.testing.assert_close(
            self.destination.storage[2][0], self.source.storage[2][1], rtol=0, atol=0
        )
        self.assertTrue(torch.all(self.destination.storage[7][0] == -7))


class DeviceCopyTests(PinnedHardwareTestCase):
    def test_gpu_host_gpu_roundtrip_is_exact_and_copy_does_not_publish(self):
        device = StatePool(
            SHAPES,
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cuda",
        )
        states = StateRegistry(device)
        handle = states.create_empty()
        record = states.resolve(handle)
        host = host_pool(2)
        host.take_slot()
        host_lease = host.take_slot()
        expected = {}
        for layer, tensor in device.storage.items():
            expected[layer] = (
                torch.arange(tensor[0].numel(), dtype=torch.float32).reshape(
                    tensor[0].shape
                )
                / 7
            )
            tensor[record.physical.slot_id].copy_(expected[layer])
        copy_device_to_host(device, record.physical, host, host_lease)
        # No extra synchronize: D2H must already be readable when it returns.
        for layer in SHAPES:
            torch.testing.assert_close(
                host.storage[layer][host_lease.slot_id], expected[layer], rtol=0, atol=0
            )
        device.zero_slot(record.physical)
        copy_host_to_device(host, host_lease, device, record.physical)
        for layer in SHAPES:
            torch.testing.assert_close(
                device.storage[layer][record.physical.slot_id].cpu(),
                expected[layer],
                rtol=0,
                atol=0,
            )
        self.assertEqual(record.content_version, 0)
        self.assertFalse(record.has_memory)
        self.assertEqual(states.resolve(handle).physical, record.physical)
        host.return_slot(host_lease)
        states.release(handle)

    def test_wrong_lease_kind_and_wrong_device_are_rejected(self):
        device = StatePool(
            SHAPES,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cpu",
        )
        lease = device.take_slot()
        host = host_pool(1)
        host_lease = host.take_slot()
        with self.assertRaises(SessionError):
            copy_host_to_device(
                host,
                host_lease,
                device,
                PhysicalHostSlotLease(lease.slot_id, lease.generation),
            )
        with self.assertRaises(ValueError):
            copy_device_to_host(device, lease, host, host_lease)
        for tensor in host.storage.values():
            self.assertEqual(torch.count_nonzero(tensor), 0)


class PagedCopyTests(PinnedHardwareTestCase):
    def test_adjacent_page_io_merges_only_within_the_same_slab(self):
        from memt_stack.inference.runtime.state.copy_validation import validate_copy
        from memt_stack.inference.runtime.state.host import HostStatePool
        from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        shapes = {0: (1, 3, 8, 8)}
        host = HostStatePool(shapes, config=HostPoolConfig(1, 768))
        source = host.take_slot()
        for slab_bytes, extents in ((256, 3), (512, 2), (1024, 1)):
            with self.subTest(slab_bytes=slab_bytes):
                gpu = PagedStatePool(
                    shapes,
                    max_sessions_per_rank=1,
                    max_inflight_commits_per_rank=1,
                    gpu_slots=1,
                    device="cuda",
                    page_slab_bytes=slab_bytes,
                )
                target = gpu.take_slot()
                buffers = validate_copy(
                    host, source, gpu, target, devices=("cpu", "cuda")
                )
                self.assertEqual(len(buffers), extents)
                self.assertEqual(sum(b.source.numel() for b in buffers), 192)
                host.write_layer(source.slot_id, 0, torch.randn(1, 3, 8, 8))
                copy_host_to_device(host, source, gpu, target)
                torch.testing.assert_close(
                    gpu.read_layer(target.slot_id, 0).cpu(),
                    host.read_layer(source.slot_id, 0),
                    rtol=0,
                    atol=0,
                )
                gpu.return_slot(target)
        host.return_slot(source)

    def test_host_round_trip_and_partial_failure_keep_page_owners(self):
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        host = host_pool(2)
        gpu = PagedStatePool(
            SHAPES,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
            page_slab_bytes=256,
        )
        source, target = host.take_slot(), host.take_slot()
        physical = gpu.take_slot()
        for layer in host.storage:
            host.storage[layer][source.slot_id].normal_()
        copy_host_to_device(host, source, gpu, physical)
        copy_device_to_host(gpu, physical, host, target)
        for layer in host.storage:
            torch.testing.assert_close(
                host.storage[layer][source.slot_id],
                host.storage[layer][target.slot_id],
                rtol=0,
                atol=0,
            )
        read = gpu.read_layer(physical.slot_id, 2).clone()
        original = torch.Tensor.copy_
        calls = 0

        def fail_second(tensor, data, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected page copy failure")
            return original(tensor, data, **kwargs)

        with (
            patch.object(torch.Tensor, "copy_", fail_second),
            self.assertRaisesRegex(RuntimeError, "page copy"),
        ):
            copy_device_to_host(gpu, physical, host, target)
        gpu.validate_access(physical)
        torch.testing.assert_close(
            gpu.read_layer(physical.slot_id, 2), read, rtol=0, atol=0
        )
        gpu.return_slot(physical)
        host.return_slot(source)
        host.return_slot(target)
