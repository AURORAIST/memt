"""Operation identity, bounded windows, rollback and DMA lifetime invariants."""

from unittest.mock import patch

import pytest
import torch

from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.replicas import PageReplicaManager


def fixture(buffers=1):
    pages = PageManager({(2, 2): 8}, max_bytes=4096)
    refs = [pages.allocate((2, 2)) for _ in range(3)]
    for index, ref in enumerate(refs):
        pages.write(ref, 0, 0, torch.full((2, 2), float(index + 1)))
    windows = PageReplicaManager(pages, 32, buffers=buffers, device="cpu")
    return pages, refs, windows


def test_oversized_batch_is_rejected_before_pins_or_copies():
    pages, refs, windows = fixture()
    before = {ref: rec.references for ref, rec in pages.records.items()}
    with pytest.raises(MemoryError):
        windows.prefetch(refs)
    assert before == {ref: rec.references for ref, rec in pages.records.items()}
    assert windows.counters["h2d_bytes"] == 0


def test_hot_revision_reuses_replica_and_changed_revision_reloads():
    pages, refs, windows = fixture()
    for _ in range(2):
        ticket = windows.prefetch(refs[:2])
        views = windows.wait(ticket)
        assert torch.equal(views[refs[1]], torch.full((2, 2), 2.0))
        windows.finish(ticket)
    assert windows.counters["h2d_bytes"] == 32
    assert windows.counters["cache_hits"] == 1
    pages.write(refs[0], 0, 0, torch.full((2, 2), 9.0))
    ticket = windows.prefetch(refs[:2])
    assert torch.all(windows.wait(ticket)[refs[0]] == 9)
    windows.finish(ticket)
    assert windows.counters["h2d_bytes"] == 64


def test_late_completion_cannot_release_a_reused_lane():
    _pages, refs, windows = fixture()
    old = windows.prefetch(refs[:1])
    windows.finish(old)
    new = windows.prefetch(refs[1:2])
    with pytest.raises(RuntimeError, match="Stale"):
        windows.wait(old)
    windows.finish(old)
    assert windows._live[0] is new
    windows.finish(new)


def test_partial_submission_preserves_authoritative_host_pages():
    pages, refs, windows = fixture()
    before = [pages._view(ref).clone() for ref in refs]
    original = windows._version
    with patch.object(
        windows,
        "_version",
        side_effect=[original(refs[0]), RuntimeError("injected revision failure")],
    ):
        with pytest.raises(RuntimeError, match="injected"):
            windows.prefetch(refs[:2])
    assert not windows._live
    for ref, expected in zip(refs, before, strict=True):
        assert torch.equal(pages._view(ref), expected)
        assert pages.records[ref].references == 1


def test_unconfirmed_completion_retains_lane_and_source_until_drain():
    pages, refs, windows = fixture()
    ticket = windows.prefetch(refs[:1])
    with patch.object(
        ticket.ready, "synchronize", side_effect=RuntimeError("unconfirmed")
    ):
        with pytest.raises(RuntimeError, match="unconfirmed"):
            windows.finish(ticket)
    assert ticket.failed and not ticket.released
    assert pages.records[refs[0]].references == 2
    with pytest.raises(RuntimeError, match="unconfirmed"):
        windows.prefetch(refs[1:2])
    windows.drain()
    assert not windows._live and not windows.quarantine
    assert pages.records[refs[0]].references == 1


def test_finish_failure_skips_authoritative_commit_and_preserves_host_replica():
    pages, refs, windows = fixture()
    ticket = windows.prefetch(refs[:1])
    windows.wait(ticket)
    before = pages._view(refs[0]).clone()
    committed = []

    class _Tx:
        def write(self, region, host):
            committed.append(host.clone())

    windows.stage_write(ticket, _Tx(), slice(None), torch.full((2, 2), 7.0))
    with patch.object(
        ticket.ready, "synchronize", side_effect=RuntimeError("d2h failed")
    ):
        with pytest.raises(RuntimeError, match="d2h failed"):
            windows.finish(ticket)
    # The authoritative commit never ran, so the Host replica is untouched and
    # the pinned page is retained until drain reclaims it.
    assert not committed
    assert torch.equal(pages._view(refs[0]), before)
    assert ticket.failed and ticket.lane in windows.quarantine
    assert pages.records[refs[0]].references == 2
    windows.drain()
    assert not windows._live and not windows.quarantine
    assert pages.records[refs[0]].references == 1


def test_two_lanes_have_independent_generations_and_bounded_storage():
    pages, refs, windows = fixture(2)
    first = windows.prefetch(refs[:1], lane=0)
    second = windows.prefetch(refs[1:], lane=1)
    assert windows.nbytes == 64 and windows.staging_bytes == 128
    assert torch.all(windows.wait(first)[refs[0]] == 1)
    assert torch.all(windows.wait(second)[refs[2]] == 3)
    windows.finish(first)
    assert not second.released
    windows.finish(second)
    assert all(rec.references == 1 for rec in pages.records.values())


def test_late_tenant_binding_restores_live_concurrent_peak():
    from memt_stack.inference.runtime.matrix.ledger import Ledger

    ledger = Ledger()
    ledger.record_reservation("a", "r1", object(), "hbm", 100)
    ledger.bind_tenant("a", "T")
    ledger.bind_tenant("b", "T")
    ledger.record_reservation("b", "r2", object(), "hbm", 100)
    assert ledger.snapshot()["by_tenant"]["T"]["peak_bytes"] == 200


def test_ledger_request_history_is_bounded_without_losing_lifetime_totals():
    from memt_stack.inference.runtime.matrix.ledger import Ledger

    ledger = Ledger()
    ledger.request_record_limit = 8
    for request in range(40):
        ledger.record_transfer("x", str(request), "h2d", 16)
        ledger.record_reservation("x", str(request), request, "hbm", 16)
        ledger.release_reservation("x", str(request), request)
    snapshot = ledger.snapshot()
    assert snapshot["totals"]["h2d_bytes"] == 40 * 16
    assert len(snapshot["by_request"]) <= 8
    assert not ledger._logical and not ledger._physical and not ledger._live
    for _ in range(600):
        ledger.record_decision("x", "reusable", "same")
    assert len(ledger.snapshot()["by_object"]["x"]["decisions"]) == 256


def test_recycled_slot_does_not_reassign_historical_costs_to_next_tenant():
    from memt_stack.inference.runtime.matrix.ledger import Ledger

    ledger = Ledger()
    ledger.bind_tenant(0, "a")
    ledger.record_transfer(0, "a-request", "h2d", 100)
    ledger.unbind_tenant(0)
    ledger.bind_tenant(0, "b")
    ledger.record_transfer(0, "b-request", "h2d", 20)
    tenants = ledger.snapshot()["by_tenant"]
    assert tenants["a"]["h2d_bytes"] == 100
    assert tenants["b"]["h2d_bytes"] == 20
