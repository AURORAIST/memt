"""Entry-point resolution for adapters.

The core never imports an adapter module. ``load`` resolves the
``memt_stack.matrix_memory.adapters`` entry-point group explicitly, so importing ``gmmr`` has no
adapter side effects.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import AdapterLoadError

ENTRY_POINT_GROUP = "memt_stack.matrix_memory.adapters"


@dataclass(frozen=True)
class AdapterInfo:
    """One installed adapter entry point."""

    name: str
    target: str


def _discover(entry_points=None):
    if entry_points is not None:
        return tuple(entry_points)
    from importlib.metadata import entry_points as discover

    try:
        return tuple(discover(group=ENTRY_POINT_GROUP))
    except TypeError:  # pragma: no cover - Python < 3.10 metadata API
        return tuple(discover().get(ENTRY_POINT_GROUP, ()))


def registry(*, entry_points=None) -> tuple[AdapterInfo, ...]:
    """List installed adapters without importing them."""
    return tuple(
        AdapterInfo(name=point.name, target=getattr(point, "value", ""))
        for point in _discover(entry_points)
    )


def load(name: str, *, entry_points=None):
    """Import and instantiate one adapter by entry-point name."""
    for point in _discover(entry_points):
        if point.name != name:
            continue
        try:
            factory = point.load()
        except Exception as exc:
            raise AdapterLoadError(
                f"adapter entry point {name!r} failed to import "
                f"({getattr(point, 'value', '?')})"
            ) from exc
        try:
            adapter = factory() if callable(factory) else factory
        except Exception as exc:
            raise AdapterLoadError(
                f"adapter entry point {name!r} failed to construct"
            ) from exc
        if not callable(getattr(adapter, "open", None)) or not callable(
            getattr(adapter, "close", None)
        ):
            raise AdapterLoadError(
                f"adapter {name!r} does not implement open()/close()"
            )
        return adapter
    raise AdapterLoadError(
        f"no adapter registered as {name!r} in entry-point group {ENTRY_POINT_GROUP}"
    )
