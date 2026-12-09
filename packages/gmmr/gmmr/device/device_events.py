from __future__ import annotations

from threading import Event
from typing import Any, Optional


class CompletedDeviceEvent:
    """An already-completed event used by synchronous backends."""

    def query(self) -> bool:
        return True

    def synchronize(self, timeout: Optional[float] = None) -> None:
        return None

    def wait_on(self, stream: Any) -> None:
        return None


class ManualDeviceEvent:
    """Controllable event for deterministic lifetime and concurrency tests.

    This is a CPU test primitive, not a CUDA event or GPU simulator. Tests
    explicitly call ``set_complete()`` when the represented work is complete.
    """

    def __init__(self, *, complete: bool = False):
        self._event = Event()
        if complete:
            self._event.set()
        self.waited_on_streams = []

    def query(self) -> bool:
        return self._event.is_set()

    def synchronize(self, timeout: Optional[float] = None) -> None:
        completed = self._event.wait(timeout=timeout)
        if not completed:
            raise TimeoutError("ManualDeviceEvent did not complete before timeout")

    def set_complete(self) -> None:
        self._event.set()

    def wait_on(self, stream: Any) -> None:
        """Model a cross-stream dependency by recording the requested wait."""
        self.waited_on_streams.append(stream)


class TorchCudaEvent:
    """Thin wrapper around ``torch.cuda.Event`` with a uniform GMMR API."""

    def __init__(self, event, torch_module, device):
        self._event = event
        self._torch = torch_module
        self.device = device

    def query(self) -> bool:
        return bool(self._event.query())

    def synchronize(self, timeout: Optional[float] = None) -> None:
        # PyTorch's CUDA Event synchronize currently has no timeout parameter.
        self._event.synchronize()

    def wait_on(self, stream: Any) -> None:
        stream_device = getattr(stream, "device", self.device)
        if self._torch.device(stream_device) != self._torch.device(self.device):
            raise ValueError(
                f"stream device {stream_device} does not match event device {self.device}"
            )
        self._event.wait(stream)


_REQUIRED_EVENT_METHODS = ("query", "synchronize")


def validate_device_event(event: Any) -> None:
    """Validate the minimal completion-event contract used by DevicePool."""
    missing = [name for name in _REQUIRED_EVENT_METHODS if not callable(getattr(event, name, None))]
    if missing:
        raise TypeError(
            "device event must provide callable " + " and ".join(missing)
        )
