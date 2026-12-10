"""Explicit lifecycle for one physical execution window in a native group."""

from dataclasses import dataclass, field
from enum import Enum


class NativeSlotState(str, Enum):
    IDLE = "idle"
    PREPARING = "preparing"
    INPUT_PENDING = "input_pending"
    INPUT_READY = "input_ready"
    COMPUTE_PENDING = "compute_pending"
    COMPUTE_READY = "compute_ready"
    OUTPUT_PENDING = "output_pending"
    FENCED = "fenced"
    RECLAIMED = "reclaimed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NativeSlotEvent:
    phase: str
    event: object = field(repr=False, compare=False)
    stream_id: int


@dataclass(frozen=True)
class NativeSlotFenceReceipt:
    lane_id: int
    slot_id: int
    tile_id: str | None
    events: tuple[NativeSlotEvent, ...]

    def synchronize(self):
        # Any failure leaves the owning Slot UNKNOWN and its resources quarantined.
        for item in self.events:
            item.event.synchronize()
        return self


def record_slot_event(slot, phase, stream):
    """Record a device-side event after work already enqueued on the stream."""
    if stream is None:
        return None
    import torch

    event = torch.cuda.Event(enable_timing=True)
    event.record(stream)
    item = NativeSlotEvent(phase=phase, event=event, stream_id=id(stream))
    slot.events[phase] = item
    return item


_TRANSITIONS = {
    NativeSlotState.IDLE: {NativeSlotState.PREPARING},
    NativeSlotState.PREPARING: {NativeSlotState.INPUT_PENDING, NativeSlotState.UNKNOWN},
    NativeSlotState.INPUT_PENDING: {NativeSlotState.INPUT_READY, NativeSlotState.UNKNOWN},
    NativeSlotState.INPUT_READY: {NativeSlotState.COMPUTE_PENDING, NativeSlotState.UNKNOWN},
    NativeSlotState.COMPUTE_PENDING: {
        NativeSlotState.COMPUTE_READY, NativeSlotState.UNKNOWN,
    },
    NativeSlotState.COMPUTE_READY: {
        NativeSlotState.OUTPUT_PENDING, NativeSlotState.FENCED, NativeSlotState.UNKNOWN,
    },
    NativeSlotState.OUTPUT_PENDING: {NativeSlotState.FENCED, NativeSlotState.UNKNOWN},
    NativeSlotState.FENCED: {NativeSlotState.RECLAIMED},
    NativeSlotState.RECLAIMED: {NativeSlotState.PREPARING},
    NativeSlotState.UNKNOWN: set(),
}


@dataclass
class NativeExecutionSlot:
    """Host-side lifecycle record; it does not itself claim a CUDA fence."""

    slot_id: int
    lane_id: int
    window_id: int
    state: NativeSlotState = NativeSlotState.IDLE
    tile_id: str | None = None
    input_versions: tuple = ()
    stream: object = field(default=None, repr=False, compare=False)
    event: object = field(default=None, repr=False, compare=False)
    fence_receipt: object = field(default=None, repr=False, compare=False)
    error: str | None = None
    events: dict = field(default_factory=dict, repr=False)

    def transition(self, target, *, tile_id=None, input_versions=None,
                   stream=None, event=None, fence_receipt=None, error=None):
        target = NativeSlotState(target)
        if target not in _TRANSITIONS[self.state]:
            raise RuntimeError(
                f"invalid native slot transition: {self.state.value} -> {target.value}"
            )
        self.state = target
        if tile_id is not None:
            self.tile_id = str(tile_id)
        if input_versions is not None:
            self.input_versions = tuple(input_versions)
        if stream is not None:
            self.stream = stream
        if event is not None:
            self.event = event
        if fence_receipt is not None:
            self.fence_receipt = fence_receipt
        if error is not None:
            self.error = str(error)
        if target == NativeSlotState.RECLAIMED:
            self.events.clear()
            self.tile_id = None
            self.input_versions = ()
            self.stream = None
            self.event = None
            self.fence_receipt = None
            self.error = None
        return self
