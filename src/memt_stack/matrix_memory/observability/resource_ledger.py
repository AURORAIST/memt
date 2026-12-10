"""Thread-safe, append-only resource event ledger for matrix-memory experiments.

The ledger is deliberately observational: it does not own allocations, leases,
transfers, or transaction state. Runtime components emit immutable events after
their underlying operation has reached the state described by the event.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from time import monotonic_ns
from typing import Any
from uuid import uuid4

SCHEMA_VERSION = 1
RESOURCE_TIERS = frozenset({"hbm", "host", "ssd"})
EVENT_TYPES = frozenset(
    {
        "allocate",
        "release",
        "pin",
        "unpin",
        "h2d",
        "d2h",
        "host_copy",
        "ssd_read",
        "ssd_write",
        "kernel",
        "commit",
        "abort",
        "rollback",
        "invalidate",
        "rebuild",
        "transform",
        "metadata",
        "evict",
        "sample",
    }
)
_ALLOCATION_EVENTS = frozenset({"allocate", "release"})


class ResourceLedgerError(ValueError):
    """Invalid or inconsistent resource-ledger event stream."""


def _optional_text(value: str | None, name: str) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ResourceLedgerError(f"{name} must be a non-empty string or None")


@dataclass(frozen=True)
class ResourceEvent:
    """One normalized resource event; all timestamps use monotonic nanoseconds."""

    schema_version: int
    event_id: str
    run_id: str
    event_type: str
    start_ns: int
    end_ns: int
    bytes: int = 0
    workload_id: str | None = None
    policy: str | None = None
    scheduler: str | None = None
    tenant_id: str | None = None
    session_id: str | None = None
    model_version: str | None = None
    patch_id: str | None = None
    object_id: str | None = None
    logical_version: str | None = None
    page_id: str | None = None
    tile_id: str | None = None
    transaction_id: str | None = None
    resource_id: str | None = None
    resource_tier: str | None = None
    source_tier: str | None = None
    destination_tier: str | None = None
    active: bool | None = None
    locked: bool | None = None
    in_flight: bool | None = None
    status: str = "ok"
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ResourceLedgerError(
                f"unsupported resource event schema version {self.schema_version}"
            )
        for value, name in (
            (self.event_id, "event_id"),
            (self.run_id, "run_id"),
            (self.event_type, "event_type"),
            (self.status, "status"),
        ):
            if not isinstance(value, str) or not value:
                raise ResourceLedgerError(f"{name} must be a non-empty string")
        if self.event_type not in EVENT_TYPES:
            raise ResourceLedgerError(f"unsupported event_type {self.event_type!r}")
        for value, name in (
            (self.start_ns, "start_ns"),
            (self.end_ns, "end_ns"),
            (self.bytes, "bytes"),
        ):
            if type(value) is not int or value < 0:
                raise ResourceLedgerError(f"{name} must be a non-negative integer")
        if self.end_ns < self.start_ns:
            raise ResourceLedgerError("end_ns must be greater than or equal to start_ns")
        for value, name in (
            (self.workload_id, "workload_id"),
            (self.policy, "policy"),
            (self.scheduler, "scheduler"),
            (self.tenant_id, "tenant_id"),
            (self.session_id, "session_id"),
            (self.model_version, "model_version"),
            (self.patch_id, "patch_id"),
            (self.object_id, "object_id"),
            (self.logical_version, "logical_version"),
            (self.page_id, "page_id"),
            (self.tile_id, "tile_id"),
            (self.transaction_id, "transaction_id"),
            (self.resource_id, "resource_id"),
            (self.reason, "reason"),
        ):
            _optional_text(value, name)
        for value, name in (
            (self.resource_tier, "resource_tier"),
            (self.source_tier, "source_tier"),
            (self.destination_tier, "destination_tier"),
        ):
            if value is not None and value not in RESOURCE_TIERS:
                raise ResourceLedgerError(
                    f"{name} must be one of {sorted(RESOURCE_TIERS)} or None"
                )
        for value, name in (
            (self.active, "active"),
            (self.locked, "locked"),
            (self.in_flight, "in_flight"),
        ):
            if value is not None and type(value) is not bool:
                raise ResourceLedgerError(f"{name} must be bool or None")
        if self.event_type == "sample" and self.resource_tier is None:
            raise ResourceLedgerError("sample events require resource_tier")
        if self.event_type in _ALLOCATION_EVENTS:
            if self.resource_id is None or self.resource_tier is None:
                raise ResourceLedgerError(
                    f"{self.event_type} events require resource_id and resource_tier"
                )
            if self.bytes <= 0:
                raise ResourceLedgerError(f"{self.event_type} events require bytes > 0")
        if self.event_type in {"h2d", "d2h", "host_copy", "ssd_read", "ssd_write"}:
            if self.source_tier is None or self.destination_tier is None:
                raise ResourceLedgerError(
                    f"{self.event_type} events require source_tier and destination_tier"
                )
            if self.bytes <= 0:
                raise ResourceLedgerError(f"{self.event_type} events require bytes > 0")
        if not isinstance(self.metadata, dict):
            raise ResourceLedgerError("metadata must be a JSON object")
        try:
            json.dumps(self.metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ResourceLedgerError("metadata must contain JSON-compatible values") from exc

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceCostLedger:
    """Thread-safe in-memory event log with JSONL persistence and cost summaries.

    Allocation/release events provide exact managed-pool occupancy accounting.
    Transfer and operation durations describe the timing scope supplied by the
    emitting component; CUDA host-enqueue time is not represented as GPU time.
    """

    def __init__(
        self,
        *,
        run_id: str | None = None,
        workload_id: str | None = None,
        context: dict[str, Any] | None = None,
    ):
        self.run_id = run_id or f"run-{uuid4().hex}"
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("run_id must be a non-empty string")
        self._context = dict(context or {})
        self._context.setdefault("workload_id", workload_id)
        self._events: list[ResourceEvent] = []
        self._event_ids: set[str] = set()
        self._lock = RLock()

    def record(self, event_type: str, **fields) -> ResourceEvent:
        """Validate and append an event, filling run ID and monotonic timestamps."""
        start_ns = fields.pop("start_ns", None)
        if start_ns is None:
            start_ns = monotonic_ns()
        end_ns = fields.pop("end_ns", start_ns)
        values = dict(self._context)
        values.update(fields)
        values.setdefault("schema_version", SCHEMA_VERSION)
        values.setdefault("event_id", f"event-{uuid4().hex}")
        values.setdefault("run_id", self.run_id)
        values.setdefault("start_ns", start_ns)
        values.setdefault("end_ns", end_ns)
        values.setdefault("metadata", {})
        event = ResourceEvent(event_type=event_type, **values)
        return self.append(event)

    def append(self, event: ResourceEvent) -> ResourceEvent:
        if not isinstance(event, ResourceEvent):
            raise TypeError("event must be a ResourceEvent")
        with self._lock:
            if event.event_id in self._event_ids:
                raise ResourceLedgerError(f"duplicate event_id {event.event_id!r}")
            self._events.append(event)
            self._event_ids.add(event.event_id)
        return event

    def events(self) -> tuple[ResourceEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def to_jsonl(self) -> str:
        return "".join(
            json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            + "\n"
            for event in self.events()
        )

    def write_jsonl(self, path: str | Path, *, append: bool = False) -> int:
        """Write the current event snapshot as UTF-8 JSONL and return event count."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        events = self.events()
        mode = "a" if append else "w"
        with destination.open(mode, encoding="utf-8", newline="\n") as stream:
            for event in events:
                stream.write(
                    json.dumps(
                        event.to_dict(),
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                )
                stream.write("\n")
        return len(events)

    @classmethod
    def read_jsonl(cls, path: str | Path) -> "ResourceCostLedger":
        """Load a JSONL event log; malformed lines fail with their line number."""
        source = Path(path)
        ledger = cls()
        with source.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    event = ResourceEvent(**payload)
                    ledger.append(event)
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ResourceLedgerError(
                        f"invalid resource event at {source}:{line_number}: {exc}"
                    ) from exc
        if ledger.events():
            ledger.run_id = ledger.events()[0].run_id
        return ledger

    def summary(self, *, end_ns: int | None = None) -> dict[str, Any]:
        """Summarize event counts, bytes, durations, and managed-tier occupancy.

        Byte-nanoseconds are integrated from allocate/release transitions. If
        end_ns is supplied, still-live allocations are integrated through that
        boundary. Without it, integration ends at the final event timestamp.
        """
        events = self.events()
        counts: dict[str, int] = {}
        bytes_by_type: dict[str, int] = {}
        completed_bytes_by_type: dict[str, int] = {}
        duration_by_type: dict[str, int] = {}
        for event in events:
            counts[event.event_type] = counts.get(event.event_type, 0) + 1
            bytes_by_type[event.event_type] = (
                bytes_by_type.get(event.event_type, 0) + event.bytes
            )
            duration_by_type[event.event_type] = (
                duration_by_type.get(event.event_type, 0) + event.duration_ns
            )
            if event.status in {"ok", "completed", "committed"}:
                completed_bytes_by_type[event.event_type] = (
                    completed_bytes_by_type.get(event.event_type, 0) + event.bytes
                )

        if end_ns is not None and (type(end_ns) is not int or end_ns < 0):
            raise ValueError("end_ns must be a non-negative integer or None")
        final_event_ns = max((event.start_ns for event in events), default=0)
        boundary_ns = final_event_ns if end_ns is None else end_ns
        if boundary_ns < final_event_ns:
            raise ValueError("end_ns cannot precede the last event")

        occupancy_byte_ns = {tier: 0 for tier in RESOURCE_TIERS}
        sampled_occupancy_byte_ns = {tier: 0 for tier in RESOURCE_TIERS}
        sample_count_by_tier = {tier: 0 for tier in RESOURCE_TIERS}
        for tier in RESOURCE_TIERS:
            samples = sorted(
                (event for event in events
                 if event.event_type == "sample" and event.resource_tier == tier),
                key=lambda event: event.start_ns,
            )
            sample_count_by_tier[tier] = len(samples)
            for current, following in zip(samples, samples[1:]):
                sampled_occupancy_byte_ns[tier] += current.bytes * (
                    following.start_ns - current.start_ns
                )
            if end_ns is not None and samples:
                sampled_occupancy_byte_ns[tier] += samples[-1].bytes * (
                    boundary_ns - samples[-1].start_ns
                )
        current_bytes = {tier: 0 for tier in RESOURCE_TIERS}
        live_allocations: dict[tuple[str, str], int] = {}
        transitions = sorted(
            (
                event
                for event in events
                if event.event_type in _ALLOCATION_EVENTS
                and event.status in {"ok", "completed"}
            ),
            key=lambda event: (
                event.start_ns,
                0 if event.event_type == "allocate" else 1,
                event.event_id,
            ),
        )
        last_ns = transitions[0].start_ns if transitions else boundary_ns
        for event in transitions:
            tier = event.resource_tier
            key = (tier, event.resource_id)
            occupancy_byte_ns[tier] += current_bytes[tier] * (
                event.start_ns - last_ns
            )
            if event.event_type == "allocate":
                if key in live_allocations:
                    raise ResourceLedgerError(
                        f"resource {event.resource_id!r} allocated twice in tier {tier}"
                    )
                live_allocations[key] = event.bytes
                current_bytes[tier] += event.bytes
            else:
                allocated = live_allocations.get(key)
                if allocated is None:
                    raise ResourceLedgerError(
                        f"resource {event.resource_id!r} released without allocation"
                    )
                if allocated != event.bytes:
                    raise ResourceLedgerError(
                        f"resource {event.resource_id!r} release size {event.bytes} "
                        f"does not match allocation size {allocated}"
                    )
                del live_allocations[key]
                current_bytes[tier] -= event.bytes
            last_ns = event.start_ns
        if transitions:
            for tier in RESOURCE_TIERS:
                occupancy_byte_ns[tier] += current_bytes[tier] * (
                    boundary_ns - last_ns
                )

        native_group = _native_group_summary(events)

        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "event_count": len(events),
            "counts_by_event_type": dict(sorted(counts.items())),
            "bytes_by_event_type": dict(sorted(bytes_by_type.items())),
            "completed_bytes_by_event_type": dict(sorted(completed_bytes_by_type.items())),
            "duration_ns_by_event_type": dict(sorted(duration_by_type.items())),
            "occupancy_byte_ns": dict(sorted(occupancy_byte_ns.items())),
            "occupancy_byte_seconds": {
                tier: value / 1_000_000_000
                for tier, value in sorted(occupancy_byte_ns.items())
            },
            "sampled_occupancy_byte_ns": dict(sorted(sampled_occupancy_byte_ns.items())),
            "sampled_occupancy_byte_seconds": {
                tier: value / 1_000_000_000
                for tier, value in sorted(sampled_occupancy_byte_ns.items())
            },
            "sample_count_by_tier": dict(sorted(sample_count_by_tier.items())),
            "current_bytes_by_tier": dict(sorted(current_bytes.items())),
            "live_allocation_count": len(live_allocations),
            "summary_end_ns": boundary_ns,
            "native_group": native_group,
        }


def _native_group_summary(events: tuple[ResourceEvent, ...]) -> dict[str, Any]:
    """Aggregate ``phase=native_group_report`` metadata events for U5 metrics.

    These events carry scheduler cost plus logical/actual transfer bytes from
    the VABP executor. They are observational only; this summary derives
    totals and a resident-hit rate so metrics and cost reports share one
    calculation instead of re-parsing metadata independently.
    """
    reports = 0
    scheduler_seconds = 0.0
    estimated = actual = lanes = pages = hits = 0
    fallbacks = 0
    for event in events:
        if event.event_type != "metadata":
            continue
        metadata = event.metadata
        if metadata.get("phase") != "native_group_report":
            continue
        reports += 1
        scheduler_seconds += float(metadata.get("scheduler_seconds", 0.0) or 0.0)
        estimated += sum(metadata.get("estimated_transfer_bytes", ()) or ())
        actual += sum(metadata.get("actual_transfer_bytes", ()) or ())
        lanes += int(metadata.get("lanes", 0) or 0)
        pages += int(metadata.get("pages", 0) or 0)
        hits += int(metadata.get("resident_hits", 0) or 0)
        if metadata.get("fallback_reason"):
            fallbacks += 1
    return {
        "reports": reports,
        "scheduler_seconds": scheduler_seconds,
        "estimated_transfer_bytes": int(estimated),
        "actual_transfer_bytes": int(actual),
        "lanes": lanes,
        "pages": pages,
        "resident_hits": hits,
        "resident_hit_rate": (hits / pages) if pages else None,
        "fallbacks": fallbacks,
    }
