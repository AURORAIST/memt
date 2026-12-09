"""External state slots keep MemT ownership without allocating MemT PagePools."""

import unittest
from unittest.mock import Mock

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.paged import PagedStatePool


SHAPES = {0: (1, 2, 3, 4), 3: (1, 1, 2, 5)}


class FakeExternalBackend:
    def __init__(self):
        self.pages = object()
        self.contract = object()
        self.objects = {}
        self.versions = {}
        self.create = Mock(side_effect=self._create)
        self.drop = Mock(side_effect=self._drop)
        self.collect = Mock()
        self.set_version = Mock(side_effect=self._set_version)
        self.write = Mock(side_effect=self._write)
        self.copy = Mock(side_effect=self._copy)
        self.bundle = Mock(side_effect=self._bundle)
        self.step = Mock(return_value=object())

    def _create(self, object_id):
        self.objects[object_id] = {
            layer: torch.zeros(shape, dtype=torch.float32)
            for layer, shape in SHAPES.items()
        }

    def _drop(self, object_id):
        del self.objects[object_id]
        self.versions.pop(object_id, None)

    def _set_version(self, object_id, version):
        self.versions[object_id] = version

    def _write(self, object_id, group, value, *, owner=None):
        if value is None:
            self.objects[object_id][group].zero_()
        else:
            self.objects[object_id][group].copy_(value)

    def _copy(self, source, destination, *, owner=None):
        for layer in SHAPES:
            self.objects[destination][layer].copy_(self.objects[source][layer])

    def _bundle(self, object_id):
        return self.objects[object_id]


def make_pool():
    return PagedStatePool(
        SHAPES,
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        gpu_slots=3,
        device="cpu",
        external_storage=True,
    )


class ExternalPagedStatePoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool()
        self.backend = FakeExternalBackend()
        self.pool.install_external_backend(self.backend)

    def tearDown(self):
        # Tests explicitly release every slot; this catches accidental leaks.
        self.assertEqual(self.pool.free_slots, self.pool.capacity)

    def test_external_mode_does_not_allocate_memt_pagepools(self):
        self.assertEqual(self.pool.page_pools, {})
        self.assertEqual(self.pool.nbytes, 0)
        self.assertEqual(self.pool.host_nbytes, 0)
        self.assertEqual(self.pool.storage[0].shape, (3, *SHAPES[0]))
        self.assertEqual(self.pool.storage[0].device, torch.device("cpu"))

        lease = self.pool.take_slot()
        self.assertEqual(self.backend.create.call_args.args, (lease.slot_id,))
        self.assertEqual(set(self.backend.objects[lease.slot_id]), set(SHAPES))
        self.pool.return_slot(lease)

    def test_external_backend_is_required_before_first_slot(self):
        pool = make_pool()
        with self.assertRaisesRegex(RuntimeError, "Install an external backend"):
            pool.take_slot()
        self.assertEqual(pool.free_slots, pool.capacity)

    def test_external_backend_contract_is_checked(self):
        pool = make_pool()
        with self.assertRaisesRegex(TypeError, "does not satisfy MemoryStatePool"):
            pool.install_external_backend(object())
        self.assertEqual(pool.free_slots, pool.capacity)

    def test_external_read_write_copy_zero_and_version_lifecycle(self):
        source = self.pool.take_slot()
        target = self.pool.take_slot()

        expected = torch.arange(24, dtype=torch.float32).view(1, 2, 3, 4)
        self.pool.write_layer(source.slot_id, 0, expected)
        self.pool.set_content_version(source, 4)
        self.pool.validate_content_version(source, 4)
        torch.testing.assert_close(self.backend.objects[source.slot_id][0], expected)

        self.pool.copy_slot(source, target)
        torch.testing.assert_close(
            self.backend.objects[target.slot_id][0], expected
        )
        self.pool.set_content_version(target, 4)
        self.pool.validate_content_version(target, 4)

        self.pool.zero_slot(target)
        self.assertEqual(
            torch.count_nonzero(self.backend.objects[target.slot_id][0]).item(), 0
        )
        self.assertEqual(
            torch.count_nonzero(self.backend.objects[target.slot_id][3]).item(), 0
        )

        self.pool.return_slot(target)
        self.pool.return_slot(source)
        self.assertFalse(self.backend.objects)

    def test_logical_pins_and_transfer_owners_still_guard_external_slots(self):
        lease = self.pool.take_slot()
        owner = object()
        self.pool.pin_slot(lease, owner)
        with self.assertRaises(SessionError):
            self.pool.return_slot(lease)
        self.pool.unpin_slot(lease, owner)

        transfer_owner = object()
        self.pool.acquire_transfer(lease, transfer_owner)
        with self.assertRaises(SessionError):
            self.pool.validate_read(lease)
        self.pool.release_transfer(lease, transfer_owner)
        self.pool.validate_read(lease)
        self.pool.return_slot(lease)
        self.backend.collect.assert_not_called()

    def test_stale_generation_is_rejected_before_backend_mutation(self):
        old = self.pool.take_slot()
        self.pool.return_slot(old)
        current = self.pool.take_slot()
        self.assertEqual(current.slot_id, old.slot_id)
        self.assertGreater(current.generation, old.generation)

        self.backend.set_version.reset_mock()
        with self.assertRaises(SessionError):
            self.pool.set_content_version(old, 99)
        self.backend.set_version.assert_not_called()

        self.pool.set_content_version(current, 5)
        self.pool.validate_content_version(current, 5)
        self.pool.return_slot(current)

    def test_external_mode_rejects_native_page_access(self):
        lease = self.pool.take_slot()
        with self.assertRaisesRegex(RuntimeError, "native page views"):
            self.pool.page_views(0, lease.slot_id)
        with self.assertRaisesRegex(RuntimeError, "active MemoryStep"):
            self.pool.read_layer(lease.slot_id, 0)
        with self.assertRaisesRegex(RuntimeError, "native page tables"):
            self.pool.page_table(0, [lease.slot_id])
        self.pool.return_slot(lease)

    def test_failed_backend_drop_keeps_the_slot_owned_for_retry(self):
        lease = self.pool.take_slot()
        self.backend.drop.side_effect = RuntimeError("injected drop failure")
        with self.assertRaisesRegex(RuntimeError, "injected drop failure"):
            self.pool.return_slot(lease)

        self.assertEqual(self.pool.free_slots, self.pool.capacity - 1)
        self.pool.validate_slot(lease)
        self.assertIn(lease.slot_id, self.backend.objects)

        self.backend.drop.side_effect = self.backend._drop
        self.pool.return_slot(lease)
        self.assertEqual(self.pool.free_slots, self.pool.capacity)
        self.assertNotIn(lease.slot_id, self.backend.objects)

    def test_backend_create_failure_rolls_back_slot_reservation(self):
        self.backend.create.side_effect = RuntimeError("injected create failure")
        with self.assertRaisesRegex(RuntimeError, "injected create failure"):
            self.pool.take_slot()
        self.assertEqual(self.pool.free_slots, self.pool.capacity)
        self.assertFalse(self.pool._slots._allocated)

    def test_legacy_matrix_delegate_cannot_be_installed_in_external_mode(self):
        with self.assertRaisesRegex(RuntimeError, "install_external_backend"):
            self.pool.install_matrix_delegate(object())


if __name__ == "__main__":
    unittest.main()
