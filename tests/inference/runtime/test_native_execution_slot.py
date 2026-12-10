"""CPU contract tests for explicit native execution-slot lifecycle."""

import pytest

from memt_stack.inference.runtime.matrix.native_execution_slot import (
    NativeExecutionSlot,
    NativeSlotEvent,
    NativeSlotFenceReceipt,
    NativeSlotState as S,
)


def test_slot_requires_ordered_input_compute_output_and_fence_lifecycle():
    slot = NativeExecutionSlot(slot_id=0, lane_id=1, window_id=42)
    slot.transition(S.PREPARING, tile_id="3,4", input_versions=("v1", "v2"))
    slot.transition(S.INPUT_PENDING)
    slot.transition(S.INPUT_READY)
    slot.transition(S.COMPUTE_PENDING)
    slot.transition(S.COMPUTE_READY)
    slot.transition(S.OUTPUT_PENDING)
    slot.transition(S.FENCED, fence_receipt="host-confirmed")
    assert slot.state is S.FENCED
    assert slot.fence_receipt == "host-confirmed"
    slot.transition(S.RECLAIMED)
    assert slot.state is S.RECLAIMED
    assert slot.tile_id is None
    assert slot.input_versions == ()
    assert slot.fence_receipt is None


def test_slot_reuse_starts_a_new_lifecycle_only_after_reclaim():
    slot = NativeExecutionSlot(slot_id=2, lane_id=0, window_id=7)
    slot.transition(S.PREPARING).transition(S.INPUT_PENDING)
    slot.transition(S.INPUT_READY).transition(S.COMPUTE_PENDING)
    slot.transition(S.COMPUTE_READY).transition(S.FENCED)
    slot.transition(S.RECLAIMED).transition(S.PREPARING, tile_id="next")
    assert slot.state is S.PREPARING
    assert slot.tile_id == "next"


@pytest.mark.parametrize(
    ("initial", "target"),
    [
        (S.IDLE, S.INPUT_PENDING),
        (S.INPUT_PENDING, S.COMPUTE_PENDING),
        (S.COMPUTE_PENDING, S.FENCED),
        (S.FENCED, S.OUTPUT_PENDING),
        (S.UNKNOWN, S.RECLAIMED),
        (S.RECLAIMED, S.FENCED),
    ],
)
def test_slot_rejects_skipped_or_unsafe_transitions(initial, target):
    slot = NativeExecutionSlot(slot_id=0, lane_id=0, window_id=0, state=initial)
    with pytest.raises(RuntimeError, match="invalid native slot transition"):
        slot.transition(target)


def test_unknown_is_terminal_and_preserves_diagnostic_context():
    slot = NativeExecutionSlot(slot_id=0, lane_id=0, window_id=0)
    slot.transition(S.PREPARING, tile_id="1,2")
    slot.transition(S.UNKNOWN, error="completion evidence lost")
    assert slot.state is S.UNKNOWN
    assert slot.tile_id == "1,2"
    assert slot.error == "completion evidence lost"
    with pytest.raises(RuntimeError):
        slot.transition(S.RECLAIMED)


class _FakeEvent:
    def __init__(self, name, *, fail=False):
        self.name = name
        self.fail = fail
        self.synchronized = False

    def synchronize(self):
        if self.fail:
            raise RuntimeError(f"{self.name} event failed")
        self.synchronized = True


def test_fence_receipt_synchronizes_only_its_own_slot_events_in_phase_order():
    seen = []
    class Event:
        def __init__(self, name):
            self.name = name
        def synchronize(self):
            seen.append(self.name)

    receipt = NativeSlotFenceReceipt(
        lane_id=1,
        slot_id=0,
        tile_id="4,2",
        events=(
            NativeSlotEvent("h2d", Event("h2d"), 10),
            NativeSlotEvent("compute", Event("compute"), 11),
            NativeSlotEvent("d2h", Event("d2h"), 12),
        ),
    )
    assert receipt.synchronize() is receipt
    assert seen == ["h2d", "compute", "d2h"]


def test_fence_receipt_propagates_event_failure_without_claiming_completion():
    event = _FakeEvent("d2h", fail=True)
    receipt = NativeSlotFenceReceipt(
        lane_id=0,
        slot_id=1,
        tile_id="1,1",
        events=(NativeSlotEvent("d2h", event, 99),),
    )
    with pytest.raises(RuntimeError, match="d2h event failed"):
        receipt.synchronize()
    assert not event.synchronized


def test_slot_clears_event_handles_only_after_confirmed_reclaim():
    slot = NativeExecutionSlot(slot_id=0, lane_id=0, window_id=4)
    slot.transition(S.PREPARING).transition(S.INPUT_PENDING)
    slot.events["h2d"] = NativeSlotEvent("h2d", _FakeEvent("h2d"), 1)
    slot.transition(S.INPUT_READY).transition(S.COMPUTE_PENDING)
    slot.transition(S.COMPUTE_READY).transition(S.FENCED)
    assert "h2d" in slot.events
    slot.transition(S.RECLAIMED)
    assert slot.events == {}
