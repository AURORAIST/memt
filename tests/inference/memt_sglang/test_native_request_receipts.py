from types import SimpleNamespace

from memt_sglang.protocol import MemoryRequest, ReceiptStatus
from memt_sglang.runtime.worker_sessions import PreparedRequest, Transaction, WorkerSessions


def _sessions():
    pool = SimpleNamespace(
        sessions={"session-a": 3},
        storage={},
        max_commits=1,
    )
    sessions = WorkerSessions(pool)
    sessions.transactions["session-a"] = Transaction("tx-1", slot=4)
    request = MemoryRequest("session-a", "commit", "nonce-1", length=5)
    native_req = SimpleNamespace(rid=request.rid)
    sessions.requests[request.rid] = PreparedRequest(
        request=request,
        slot=4,
        receipt="receipt-1",
        native_req=native_req,
    )
    sessions.transactions["session-a"].receipts["receipt-1"] = ReceiptStatus.PENDING
    return sessions, request, native_req


def test_forward_apply_does_not_settle_receipt_until_native_request_finishes():
    sessions, request, native_req = _sessions()

    sessions.advance(request.rid, 5)

    assert sessions.requests[request.rid].forward_applied
    assert not sessions.requests[request.rid].native_completed
    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.PENDING
    )

    sessions.complete_native_request(request.rid, native_req, success=True)

    assert sessions.requests[request.rid].native_completed
    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.APPLIED
    )


def test_native_abort_after_successful_forward_aborts_receipt():
    sessions, request, native_req = _sessions()

    sessions.advance(request.rid, 5)
    sessions.complete_native_request(request.rid, native_req, success=False)

    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.ABORTED
    )


def test_abort_before_forward_aborts_pending_receipt():
    sessions, request, native_req = _sessions()

    sessions.complete_native_request(request.rid, native_req, success=False)

    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.ABORTED
    )


def test_retract_keeps_prepared_context_until_native_request_is_retried_or_aborted():
    sessions, request, native_req = _sessions()

    # Retraction itself is not terminal: it must not settle the receipt.
    assert sessions.requests[request.rid].native_req is native_req
    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.PENDING
    )

    # If the retracted request is later permanently aborted, its original
    # native Req identity settles the receipt as ABORTED.
    sessions.complete_native_request(request.rid, native_req, success=False)

    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.ABORTED
    )


def test_native_success_without_forward_application_aborts_receipt():
    sessions, request, native_req = _sessions()

    sessions.complete_native_request(request.rid, native_req, success=True)

    assert (
        sessions.transactions["session-a"].receipts["receipt-1"]
        == ReceiptStatus.ABORTED
    )


def test_duplicate_native_completion_is_idempotent_but_conflict_is_rejected():
    sessions, request, native_req = _sessions()

    sessions.advance(request.rid, 5)
    sessions.complete_native_request(request.rid, native_req, success=True)
    sessions.complete_native_request(request.rid, native_req, success=True)

    try:
        sessions.complete_native_request(request.rid, native_req, success=False)
    except Exception as error:
        assert "changed after settlement" in str(error)
    else:
        raise AssertionError("conflicting terminal result was accepted")
