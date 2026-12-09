"""U1: managed pack payload reservations (not filesystem preallocation)."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from memt_stack.matrix_memory.core.metadata import PageKey, PageVersion
from memt_stack.matrix_memory.core.region import Region
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.storage.storage import DiskStore


def payload(n):
    return np.zeros(n, dtype=np.uint8)


@pytest.fixture
def store():
    value = DiskStore(capacity_bytes=384)
    try:
        yield value
    finally:
        value.close()


def counts(store, used, reserved):
    assert store.used_bytes == used
    assert store.reserved_payload_bytes == reserved
    assert used + reserved <= 384


def test_reserve_before_writing(store):
    a, b = store.new_pack(), store.new_pack()
    ticket = store.reserve_payload(a, "a", 256)
    with pytest.raises(ResourceBudgetExceeded):
        store.reserve_payload(b, "b", 256)
    counts(store, 0, 256)
    for _ in range(4):
        store.append_to_pack(a, payload(64), reservation=ticket)
    counts(store, 256, 0)
    with pytest.raises(ResourceBudgetExceeded):
        store.append_to_pack(a, payload(1), reservation=ticket)
    store.abort_pack(a)
    counts(store, 0, 0)
    store.reserve_payload(b, "b", 256)
    counts(store, 0, 256)


def test_legacy_append_cannot_steal_reserved_bytes(store):
    a, b = store.new_pack(), store.new_pack()
    ticket = store.reserve_payload(a, "a", 256)
    with pytest.raises(ResourceBudgetExceeded):
        store.append_to_pack(b, payload(129))
    with pytest.raises(ValueError):
        store.append_to_pack(a, payload(1))
    with pytest.raises(ValueError):
        store.append_to_pack(b, payload(1), reservation=ticket)
    store.append_to_pack(b, payload(128))
    store.append_to_pack(a, payload(256), reservation=ticket)
    counts(store, 384, 0)


def test_standalone_page_cannot_steal_reserved_bytes(store):
    pack = store.new_pack()
    store.reserve_payload(pack, "a", 256)
    page = PageVersion("page", PageKey("object", "segment", (0,)),
                       0, Region.full((129,)), "uint8")
    with pytest.raises(ResourceBudgetExceeded):
        store.create_disk_replica(page, payload(129))
    counts(store, 0, 256)


def test_partial_consumption_and_seal(store):
    pack = store.new_pack()
    ticket = store.reserve_payload(pack, "a", 256)
    store.append_to_pack(pack, payload(64), reservation=ticket)
    counts(store, 64, 192)
    store.seal_pack(pack)
    counts(store, 64, 0)
    assert store.release_payload(ticket) == 0
    store.release_pack(pack)
    counts(store, 0, 0)


def test_partial_abort_and_duplicate_release(store):
    pack = store.new_pack()
    ticket = store.reserve_payload(pack, "a", 256)
    store.append_to_pack(pack, payload(64), reservation=ticket)
    store.abort_pack(pack)
    counts(store, 0, 0)
    assert store.release_payload(ticket) == 0


def test_stale_token_cannot_release_new_reservation(store):
    pack = store.new_pack()
    old = store.reserve_payload(pack, "a", 128)
    assert store.release_payload(old) == 128
    new = store.reserve_payload(pack, "a", 256)
    assert store.release_payload(old) == 0
    with pytest.raises(ValueError):
        store.append_to_pack(pack, payload(1), reservation=old)
    counts(store, 0, 256)
    assert store.release_payload(new) == 256


def test_foreign_store_and_pack_rejected(store):
    other = DiskStore(capacity_bytes=384)
    try:
        pack = store.new_pack()
        ticket = store.reserve_payload(pack, "a", 64)
        with pytest.raises(ValueError):
            other.release_payload(ticket)
        with pytest.raises(ValueError):
            other.reserve_payload(pack, "a", 64)
        with pytest.raises(RuntimeError):
            other.append_to_pack(pack, payload(1))
        counts(store, 0, 64)
    finally:
        other.close()


def test_concurrent_reservations_are_atomic(store):
    packs = [store.new_pack(), store.new_pack()]
    barrier = Barrier(2)

    def reserve(index):
        barrier.wait(timeout=5)
        try:
            return store.reserve_payload(packs[index], str(index), 256)
        except ResourceBudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(reserve, range(2)))
    assert sum(result is not None for result in results) == 1
    counts(store, 0, 256)


class ShortWriter:
    def __init__(self, writer, truncate_fails=False):
        self.writer = writer
        self.truncate_fails = truncate_fails

    @property
    def closed(self):
        return self.writer.closed

    def write(self, data):
        return self.writer.write(data[:len(data) // 2])

    def truncate(self):
        if self.truncate_fails:
            raise OSError("injected truncate failure")
        return self.writer.truncate()

    def __getattr__(self, name):
        return getattr(self.writer, name)


def test_short_write_preserves_reservation(store):
    pack = store.new_pack()
    ticket = store.reserve_payload(pack, "a", 256)
    writer = pack.writer
    pack.writer = ShortWriter(writer)
    with pytest.raises(OSError):
        store.append_to_pack(pack, payload(64), reservation=ticket)
    assert pack.path.stat().st_size == 0
    counts(store, 0, 256)
    pack.writer = writer
    store.append_to_pack(pack, payload(256), reservation=ticket)
    counts(store, 256, 0)


def test_unknown_truncation_blocks_further_allocations(store):
    pack = store.new_pack()
    other = store.new_pack()
    ticket = store.reserve_payload(pack, "a", 256)
    pack.writer = ShortWriter(pack.writer, truncate_fails=True)
    with pytest.raises(OSError):
        store.append_to_pack(pack, payload(64), reservation=ticket)
    with pytest.raises(RuntimeError):
        store.reserve_payload(other, "b", 1)
    with pytest.raises(RuntimeError):
        store.append_to_pack(other, payload(1))
    # The true disk size is now unknown to the logical ledger.
    # Do not claim a normal capacity invariant until recovery/reconciliation.


def test_compaction_cannot_steal_reserved_bytes(store):
    old = store.new_pack()
    extent = store.append_to_pack(old, payload(64))
    store.append_to_pack(old, payload(64))
    store.seal_pack(old)
    page = PageVersion("live", PageKey("object", "segment", (0,)),
                       0, Region.full((64,)), "uint8", extent.checksum)
    store.adopt_extent(page, extent)
    store.release_pack(old)
    pending = store.new_pack()
    ticket = store.reserve_payload(pending, "b", 256)
    counts(store, 128, 256)
    assert store.compact(min_dead_ratio=0.1, min_dead_bytes=1) == (0, 0, 1)
    counts(store, 128, 256)
    assert store.release_payload(ticket) == 256
    assert store.compact(min_dead_ratio=0.1, min_dead_bytes=1) == (1, 64, 0)
    counts(store, 64, 0)
    np.testing.assert_array_equal(store.read_page(page), payload(64))
