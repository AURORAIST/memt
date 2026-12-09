"""Exclusive transfer ownership of allocated slots; no tensor or CUDA code."""

from memt_stack.inference.protocol import SessionError


class SlotGuards:
    def __init__(self):
        self._owners: dict[int, object] = {}
        self._pins: dict[int, set[object]] = {}

    def acquire(self, slot_id: int, owner: object) -> None:
        if owner is None or slot_id in self._owners or self._pins.get(slot_id):
            raise SessionError("Slot is already owned by an unfinished transfer")
        self._owners[slot_id] = owner

    def check(self, slot_id: int, owner: object = None) -> None:
        self.check_read(slot_id, owner)
        pins = self._pins.get(slot_id)
        if pins and pins != {owner}:
            raise SessionError("Slot is pinned by unfinished GPU use")

    def check_read(self, slot_id: int, owner: object = None) -> None:
        if slot_id in self._owners and self._owners[slot_id] is not owner:
            raise SessionError("Slot is protected by an unfinished transfer")

    def release(self, slot_id: int, owner: object) -> None:
        if owner is None or self._owners.get(slot_id) is not owner:
            raise SessionError("Transfer does not own this slot")
        del self._owners[slot_id]

    def pin(self, slot_id: int, owner: object):
        self.check_read(slot_id)
        pins = self._pins.setdefault(slot_id, set())
        if owner is None or owner in pins:
            raise SessionError("Invalid or duplicate slot pin")
        pins.add(owner)

    def unpin(self, slot_id: int, owner: object):
        pins = self._pins.get(slot_id)
        if not pins or owner not in pins:
            raise SessionError("Unknown slot pin")
        pins.remove(owner)
        if not pins:
            del self._pins[slot_id]
