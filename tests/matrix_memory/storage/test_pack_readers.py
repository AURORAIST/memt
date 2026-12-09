"""P1: pack read handles are long-lived, bounded, and closed before unlink."""

import os
import unittest
from unittest import mock

import numpy as np

from memt_stack.matrix_memory.storage.storage import DiskStore


def _pack_with_page(store, value=1.0):
    array = np.full((2, 2), value, dtype=np.float32)
    pack = store.new_pack()
    extent = store.append_to_pack(pack, array)
    store.seal_pack(pack)
    return pack, extent


class PackReaderTests(unittest.TestCase):
    def test_reads_reuse_one_pack_handle(self):
        store = DiskStore()
        try:
            _, extent = _pack_with_page(store)
            with mock.patch.object(os, "open", wraps=os.open) as opened:
                first = store.read_extent(extent)
                second = store.read_extent(extent)
                third = store.read_extent(extent)

            self.assertEqual(opened.call_count, 1)
            np.testing.assert_array_equal(first, np.ones((2, 2), dtype=np.float32))
            np.testing.assert_array_equal(second, first)
            np.testing.assert_array_equal(third, first)
        finally:
            store.close()

    def test_reader_lru_cap_closes_least_recently_used_pack(self):
        store = DiskStore()
        try:
            store._reader_limit = 1
            first_pack, first_extent = _pack_with_page(store, 1.0)
            second_pack, second_extent = _pack_with_page(store, 2.0)

            store.read_extent(first_extent)
            store._note_reader_use(first_pack)
            self.assertIsNotNone(first_pack.reader)
            store.read_extent(second_extent)
            store._note_reader_use(second_pack)
            self.assertIsNone(first_pack.reader)
            self.assertIsNotNone(second_pack.reader)
        finally:
            store.close()

    def test_reclaim_closes_handle_before_unlink(self):
        store = DiskStore()
        try:
            pack, extent = _pack_with_page(store)
            store.read_extent(extent)
            self.assertIsNotNone(pack.reader)

            pack.owned = False
            pack.published_refs = 0
            store._reclaim_pack(pack)

            self.assertFalse(pack.path.exists())
            self.assertIsNone(pack.reader)
        finally:
            store.close()

    def test_close_releases_all_handles(self):
        store = DiskStore()
        pack, extent = _pack_with_page(store)
        path = pack.path
        store.read_extent(extent)

        store.close()

        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
