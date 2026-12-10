"""CPU contract tests for explicit native execution-slot lifecycle."""

import pytest

from memt_stack.inference.runtime.matrix.native_execution_slot import (
    NativeExecutionSlot,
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
