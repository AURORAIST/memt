import re
import unittest
from pathlib import Path

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.core.metadata import PageKey, PageVersion
from memt_stack.matrix_memory.errors import DataCorruption, ResourceBudgetExceeded
from memt_stack.matrix_memory.storage.storage import (
    DiskStore,
    HostStore,
    PageCache,
    content_checksum,
)


def descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


def page_version(page_version_id, payload):
    array = np.ascontiguousarray(payload)
    return PageVersion(
        page_version_id=page_version_id,
        page_key=PageKey("object", "segment", (0, 0)),
        content_generation=0,
        valid_region=Region((0, 0), array.shape),
        dtype=array.dtype.name,
        content_checksum=content_checksum(array),
    )


class PageCacheInvariantTests(unittest.TestCase):
    def test_external_host_replica_is_not_served_by_cache(self):
        host = HostStore()
        cache = PageCache(host, 1024)
        payload = np.arange(4, dtype=np.float32).reshape(2, 2)
        version = page_version("pv-external", payload)
        host.create_host_replica(version, payload)

        self.assertIsNone(cache.read_if_resident(version))
        self.assertEqual(cache.used_bytes, 0)

    def test_insert_gives_up_when_everything_is_pinned(self):
        host = HostStore()
        cache = PageCache(host, 16)
        cache.set_pin_checker(lambda _page_version_id: True)
        first = page_version("pv-first", np.zeros((2, 2), dtype=np.float32))
        second = page_version("pv-second", np.zeros((2, 2), dtype=np.float32))

        self.assertIsNotNone(cache.insert(first, np.zeros((2, 2), dtype=np.float32)))
        self.assertIsNone(cache.insert(second, np.zeros((2, 2), dtype=np.float32)))
        self.assertLessEqual(cache.used_bytes, cache.capacity_bytes)

    def test_trusted_insert_skips_rehash_while_untrusted_still_verifies(self):
        host = HostStore()
        cache = PageCache(host, 1024)
        payload = np.zeros((2, 2), dtype=np.float32)
        version = page_version("pv-trusted", payload)
        corrupted = np.ones((2, 2), dtype=np.float32)

        with self.assertRaises(DataCorruption):
            cache.insert(version, corrupted)
        self.assertEqual(cache.resident_page_count, 0)

        replica = cache.insert(version, corrupted, trusted=True)
        self.assertIsNotNone(replica)
        self.assertEqual(cache.resident_page_count, 1)


class DiskCapacityTests(unittest.TestCase):
    def test_disk_replica_respects_storage_capacity(self):
        store = DiskStore(capacity_bytes=16)
        first = page_version("pv-disk-1", np.zeros((2, 2), dtype=np.float32))
        store.create_disk_replica(first, np.zeros((2, 2), dtype=np.float32))
        second = page_version("pv-disk-2", np.zeros((2, 2), dtype=np.float32))

        with self.assertRaises(ResourceBudgetExceeded):
            store.create_disk_replica(second, np.zeros((2, 2), dtype=np.float32))
        store.close()

    def test_disk_capacity_is_released_after_discard(self):
        store = DiskStore(capacity_bytes=16)
        first = page_version("pv-disk-3", np.zeros((2, 2), dtype=np.float32))
        store.create_disk_replica(first, np.zeros((2, 2), dtype=np.float32))
        store.discard_page_version(first.page_version_id)

        second = page_version("pv-disk-4", np.zeros((2, 2), dtype=np.float32))
        store.create_disk_replica(second, np.zeros((2, 2), dtype=np.float32))
        store.close()


class MetadataBudgetTests(unittest.TestCase):
    def test_metadata_budget_counts_each_identity_once(self):
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        # 4 PageVersions + 4 unique map nodes + 2 Manifests + 2 Segments + 1 Object.
        # The creation peak is 13, including the provisional shell.
        budget = ResourceBudget(cached_metadata_entries=13)
        runtime = Runtime.open(device="cpu", budget=budget)
        try:
            handle = runtime.create_matrix(descriptor((4, 4), (2, 2)), source)
            self.assertEqual(handle.descriptor().shape, (4, 4))
            self.assertEqual(runtime.manifest_store.page_map_node_count(), 4)
            self.assertEqual(runtime._metadata_entry_count(), 13)
            with self.assertRaises(ResourceBudgetExceeded):
                runtime.create_matrix(descriptor((4, 4), (2, 2)), source)
        finally:
            runtime.close()

    def test_shared_nodes_released_after_snapshot_gc(self):
        source = np.arange(16, dtype=np.float32)
        with Runtime.open(device="cpu", budget=ResourceBudget(cached_metadata_entries=64)) as rt:
            h = rt.create_matrix(descriptor((16,), (2,)), source)
            rt.collect_garbage()
            self.assertEqual(rt.manifest_store.page_map_node_count(), 8)
            with h.snapshot() as old:
                with h.begin_transaction() as tx:
                    tx.write(Region((0,), (2,)), np.array([99, 99], dtype=np.float32))
                    tx.commit()
                self.assertGreater(rt.manifest_store.page_map_node_count(), 8)
                self.assertLess(rt.manifest_store.page_map_node_count(), 16)
                rt.collect_garbage()
                np.testing.assert_array_equal(h.read(snapshot=old), source)
            rt.collect_garbage()
            self.assertEqual(rt.manifest_store.page_map_node_count(), 8)

    def test_creation_budget_rejects_one_entry_below_peak(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(cached_metadata_entries=12)) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                rt.create_matrix(descriptor((4, 4), (2, 2)))
            self.assertEqual(rt._metadata_entry_count(), 0)


class StagingAccountingTests(unittest.TestCase):
    def test_staging_disk_bytes_includes_intermediate_extents(self):
        runtime = Runtime.open(device="cpu")
        try:
            handle = runtime.create_matrix(
                descriptor((4, 4), (2, 2)), np.zeros((4, 4), dtype=np.float32)
            )
            transaction = handle.begin_transaction()
            region = Region((0, 0), (2, 2))
            transaction.write(region, np.ones((2, 2), dtype=np.float32))
            transaction.write(region, np.full((2, 2), 2, dtype=np.float32))

            self.assertEqual(transaction.staging_max_page_buffer_bytes, 16)
            self.assertGreaterEqual(transaction.staging_disk_bytes, 32)
            transaction.rollback()
        finally:
            runtime.close()


class SilentFailureTests(unittest.TestCase):
    def test_library_has_no_silently_swallowed_exceptions(self):
        package = Path(__file__).resolve().parents[2] / "memt_stack.matrix_memory"
        # adapters/ is excluded: its conformance harness raises on purpose
        # inside a try block to prove that a failing operator is reported.
        sources = sorted(package.glob("*.py"))
        for layer in ("core", "storage", "execution", "device"):
            sources.extend(sorted((package / layer).glob("*.py")))
        offenders = []
        for path in sources:
            text = path.read_text(encoding="utf-8")
            if re.search(r"except Exception:\s*\n\s*pass\b", text):
                offenders.append(str(path.relative_to(package)))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
