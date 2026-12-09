"""Reusing coordinates never reuses ownership, mutable candidates or dead pages."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import torch

from memt_stack.inference.runtime.matrix.descriptor import TileKey
from memt_stack.inference.runtime.matrix.execution import MatrixBindings, MatrixRuntime
from memt_stack.inference.runtime.matrix.page_table import PageTable
from memt_stack.inference.runtime.matrix.pages import PageManager, PageRef
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from memt_stack.inference.runtime.matrix.resolution import PageResolutionCache
from tests.inference.matrix.adapters import DynamicMatrixAdapter

A, B, OLD, NEW = (PageRef(i, object()) for i in range(4))


def test_immutable_tuple_identity_preserves_order_and_duplicates():
    cache = PageResolutionCache()
    a, b = TileKey("m", 0, 0, 0), TileKey("m", 0, 0, 1)
    table = PageTable().updated({a: A, b: B})
    keys = (b, a, b)
    assert cache.resolve(table, keys) == (B, A, B)
    with patch.object(
        PageTable, "get", side_effect=AssertionError("unexpected lookup")
    ):
        assert cache.resolve(table, keys) == (B, A, B)
    assert cache.metrics()["hits"] == 1


def test_equal_invalid_key_cannot_reuse_a_valid_identity_hit():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 1, 0)
    table = PageTable().updated({key: A})
    cache.resolve(table, (key,))
    invalid = TileKey("m", 0, True, 0)
    assert invalid == key
    with pytest.raises(ValueError, match="Invalid tile identity"):
        cache.resolve(table, (invalid,))


def test_mutable_mapping_and_key_lists_are_resolved_again():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 0, 0)
    candidate = {key: A}
    assert cache.resolve(candidate, (key,)) == (A,)
    candidate[key] = B
    assert cache.resolve(candidate, (key,)) == (B,)
    table = PageTable().updated({key: A})
    keys = [key]
    assert cache.resolve(table, keys) == (A,)
    keys.append(TileKey("m", 0, 1, 0))
    with pytest.raises(ValueError, match="No page"):
        cache.resolve(table, keys)
    assert cache.metrics()["groups"] == 0


def test_custom_lookup_keys_are_not_memoized():
    class Key:
        matrix_id, layout_epoch, row, column = "m", 0, 0, 0

    key = Key()
    cache = PageResolutionCache()
    table = PageTable().updated({TileKey("m", 0, 0, 0): A})
    keys = (key,)
    assert cache.resolve(table, keys) == (A,)
    key.row = 1
    with pytest.raises(ValueError, match="No page"):
        cache.resolve(table, keys)
    assert cache.metrics()["groups"] == 0


def test_root_updates_misses_and_rollback_remain_distinct():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 0, 0)
    keys = (key,)
    old = PageTable().updated({key: OLD})
    assert cache.resolve(old, keys) == (OLD,)
    new = old.updated({key: NEW})
    assert cache.resolve(new, keys) == (NEW,)
    assert cache.resolve(old, keys) == (OLD,)
    removed = old.updated({key: None})
    for _ in range(2):
        with pytest.raises(ValueError, match="No page"):
            cache.resolve(removed, keys)


def test_cache_does_not_retain_snapshot_roots_or_their_ownership():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 0, 0)
    table = PageTable().updated({key: A})
    cache.resolve(table, (key,))
    reference = weakref.ref(table)
    del table
    gc.collect()
    assert reference() is None
    assert cache.metrics()["groups"] == 0
    assert cache.metrics()["estimated_retained_bytes"] == cache.BASE_BYTES


def test_groups_reference_count_and_byte_budget_are_each_enforced():
    key = TileKey("m", 0, 0, 0)
    table = PageTable().updated({key: A})
    for dimension in ("groups", "refs", "bytes"):
        cache = PageResolutionCache()
        if dimension == "groups":
            cache.MAX_GROUPS = 2
        elif dimension == "refs":
            cache.MAX_REFS = 2
        else:
            cache.MAX_BYTES = cache.BASE_BYTES + cache._cost((key,), (A,)) + 1
        for _ in range(20):
            assert cache.resolve(table, tuple([key])) == (A,)
            metrics = cache.metrics()
            assert metrics["groups"] <= cache.MAX_GROUPS
            assert metrics["refs"] <= cache.MAX_REFS
            assert metrics["estimated_retained_bytes"] <= cache.MAX_BYTES
        assert cache.metrics()["evictions"] > 0


def test_oversized_groups_bypass_without_preventing_valid_resolution():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 0, 0)
    table = PageTable().updated({key: A})
    keys = (key,) * (cache.MAX_REFS + 1)
    assert cache.resolve(table, keys) == (A,) * len(keys)
    cache.MAX_BYTES = cache.BASE_BYTES
    assert cache.resolve(table, (key,)) == (A,)
    assert cache.metrics()["groups"] == 0


def test_concurrent_readers_keep_results_and_capacity_consistent():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 0, 0)
    table = PageTable().updated({key: A})
    keys = (key,)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert (
            list(executor.map(lambda _: cache.resolve(table, keys), range(100)))
            == [(A,)] * 100
        )
    assert cache.metrics()["hits"] == 99
    assert cache.metrics()["misses"] == 1


@pytest.fixture
def bindings():
    pages = PageManager({(2, 2): 12}, max_bytes=6000)
    runtime = MatrixRuntime(pages)
    adapter = DynamicMatrixAdapter((4, 4))
    runtime.segments.create("x", adapter.contract, {"matrix": torch.ones(4, 4)})
    keys = tuple(key for key, _ in adapter.contract.matrices[0].tiles())
    yield runtime, keys, adapter
    for name in tuple(runtime.segments.active):
        runtime.segments.drop(name)
    runtime.segments.collect()
    assert not pages.records


def test_cache_hits_still_pin_current_pages_and_record_reservations(bindings):
    runtime, keys, _ = bindings
    segments, pages = runtime.segments, runtime.pages
    with segments.snapshot("x") as snapshot:
        with patch.object(
            pages, "_record_reservation", wraps=pages._record_reservation
        ) as record:
            for _ in range(2):
                binding = MatrixBindings(segments, snapshot, AccessPlan())
                binding._addresses(keys, write=False)
                for ref in (snapshot.table.get(k) for k in keys):
                    assert pages.records[ref].references >= 2
                binding.close()
        assert record.call_count == 2 * len(keys)
    assert segments.page_resolutions.metrics()["hits"] == 1


def test_cache_hit_cannot_resurrect_released_pages_after_reuse(bindings):
    runtime, keys, _ = bindings
    snapshot = runtime.segments.active["x"]
    binding = MatrixBindings(runtime.segments, snapshot, AccessPlan())
    binding._addresses(keys, write=False)
    binding.close()
    runtime.segments.drop("x")
    assert not runtime.pages.records
    # Use all slots to ensure the previous physical slots are reused.
    fresh = [runtime.pages.allocate((2, 2)) for _ in range(12)]
    stale = MatrixBindings(runtime.segments, snapshot, AccessPlan())
    try:
        with pytest.raises(ValueError, match="released page"):
            stale._addresses(keys, write=False)
    finally:
        stale.close()
        runtime.pages.release_many(fresh)
    assert runtime.segments.page_resolutions.metrics()["hits"] == 1


def test_cached_refs_keep_old_snapshots_and_published_candidates_isolated(bindings):
    runtime, keys, adapter = bindings
    segments = runtime.segments
    full = adapter.contract.matrices[0].region
    with segments.snapshot("x") as old:
        old_refs = segments.page_resolutions.resolve(old.table, keys)
        for publish in (False, True):
            with runtime.transactions.begin("x", UpdatePlan((full,))) as tx:
                writer = MatrixBindings(
                    segments, tx.base, AccessPlan(writes=(full,)), tx
                )
                candidate = writer._resolve_refs(tx.owned, keys)
                assert candidate != old_refs
                for key in keys:
                    runtime.pages._view(tx.owned[key]).fill_(3.0)
                writer.close()
                if publish:
                    tx.mark_written(full)
                    tx.commit()
            current = segments.active["x"]
            refs = segments.page_resolutions.resolve(current.table, keys)
            assert (refs != old_refs) == publish
            assert segments.page_resolutions.resolve(old.table, keys) == old_refs


def test_cache_hit_defers_page_release_until_new_completion(bindings):
    class Completion:
        done = False

        def query(self):
            return self.done

    runtime, keys, _ = bindings
    segments, pages = runtime.segments, runtime.pages
    event = Completion()
    with segments.snapshot("x") as snapshot:
        first = MatrixBindings(segments, snapshot, AccessPlan())
        first._addresses(keys, write=False)
        first.close()
        second = MatrixBindings(segments, snapshot, AccessPlan(), completion=event)
        second._addresses(keys, write=False)
        segments.drop("x")
        second.close()
    assert len(pages._pending) == 1 and pages.records
    event.done = True
    pages.poll()
    assert not pages.records


def test_cache_never_retains_arbitrary_tensor_payloads():
    cache = PageResolutionCache()
    key = TileKey("m", 0, 0, 0)
    value = torch.ones(2, 2)
    table = PageTable().updated({key: value})
    cache.resolve(table, (key,))
    assert cache.metrics()["groups"] == 0
    reference = weakref.ref(value)
    del value, table
    gc.collect()
    assert reference() is None
