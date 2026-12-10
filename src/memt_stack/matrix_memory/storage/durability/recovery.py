# 启动恢复：检查点读取、journal 重放、引用校验与孤儿清理。

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Optional

from ...errors import DataCorruption, StorageFailure
from ..metadata_store import ObjectRecord
from .codecs import (
    _canonical,
    _group_from_json,
    _manifest_from_json,
    _page_from_json,
    _record_crc,
    _segment_from_delta,
    _segment_from_json,
)
from .config import (
    CHECKPOINT_ABSENT,
    CHECKPOINT_CORRUPTED,
    CHECKPOINT_NAME,
    CHECKPOINT_UNSUPPORTED_VERSION,
    CHECKPOINT_VALID,
    READABLE_CHECKPOINT_SCHEMAS,
)


@dataclass
class RecoveredState:
    pages: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    manifests: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    groups: list = field(default_factory=list)


def _read_checkpoint(root: Path) -> tuple[str, Optional[dict]]:
    """Classify ``state.json`` instead of collapsing every failure to ``None``.

    Returns ``(status, payload)`` where status is one of the ``CHECKPOINT_*``
    constants. Only ``CHECKPOINT_VALID`` carries a payload a caller may load;
    ``CHECKPOINT_CORRUPTED`` and ``CHECKPOINT_UNSUPPORTED_VERSION`` must be
    reported, never downgraded to an empty Runtime.
    """
    path = root / CHECKPOINT_NAME
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return CHECKPOINT_ABSENT, None
    except OSError:
        return CHECKPOINT_CORRUPTED, None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return CHECKPOINT_CORRUPTED, None
    if not isinstance(payload, dict):
        return CHECKPOINT_CORRUPTED, None
    schema = payload.get("schema")
    if not isinstance(schema, int) or isinstance(schema, bool):
        return CHECKPOINT_CORRUPTED, None
    expected = payload.pop("crc", None)
    if not isinstance(expected, str):
        return CHECKPOINT_CORRUPTED, None
    if expected != sha256(_canonical(payload)).hexdigest():
        return CHECKPOINT_CORRUPTED, None
    payload["crc"] = expected
    if schema not in READABLE_CHECKPOINT_SCHEMAS:
        # Checksum-valid but written by an incompatible build.
        return CHECKPOINT_UNSUPPORTED_VERSION, payload
    return CHECKPOINT_VALID, payload


@dataclass(frozen=True)
class _JournalScan:
    """Outcome of scanning the journal up to its first invalid record."""

    records: list
    discarded: int
    valid_bytes: int
    total_bytes: int


def _read_journal(path: Path, *, start_seq: int) -> _JournalScan:
    """Scan until the first invalid record and report the last valid offset.

    ``valid_bytes`` is the byte offset just past the last record that passed
    framing, JSON, CRC and sequence checks. Recovery truncates the journal back
    to it: appending after a corrupt tail would hide every later record behind
    that tail and make the journal permanently unreadable.
    """
    if not path.is_file():
        return _JournalScan([], 0, 0, 0)
    try:
        total_bytes = path.stat().st_size
    except OSError as exc:
        raise StorageFailure(f"cannot stat journal {path}: {exc}") from exc
    records = []
    discarded = 0
    valid_bytes = 0
    offset = 0
    expected_seq = None
    with path.open("rb") as stream:
        for raw in stream:
            offset += len(raw)
            if not raw.endswith(b"\n"):
                # Only an unterminated final frame is a recoverable torn write.
                discarded += 1
                break
            try:
                payload = json.loads(raw.decode("utf-8"))
                seq = payload["seq"]
                record_type = payload["type"]
                body = payload["body"]
                crc = payload["crc"]
                if (type(seq) is not int or seq <= 0
                        or not isinstance(record_type, str)
                        or not isinstance(body, dict)
                        or crc != _record_crc(seq, record_type, body)):
                    raise ValueError("invalid frame")
                if expected_seq is not None and seq != expected_seq:
                    raise ValueError("non-contiguous sequence")
                if record_type == "transaction":
                    # Historical transaction frames had no explicit version.
                    # The schema is inside the checksummed body.
                    schema = body.get("schema", 1)
                    if type(schema) is not int or schema not in READABLE_CHECKPOINT_SCHEMAS:
                        raise DataCorruption(f"unsupported journal schema {schema!r}")
                    entries = body["records"]
                    if not isinstance(entries, list) or not entries:
                        raise ValueError("empty or invalid transaction")
                    for entry in entries:
                        if (not isinstance(entry, dict)
                                or entry.get("type") not in
                                ("page", "segment", "segment_delta", "manifest", "root", "group", "drop")
                                or not isinstance(entry.get("body"), dict)):
                            raise ValueError("invalid transaction entry")
                elif record_type not in ("page", "segment", "manifest", "root", "group", "drop"):
                    raise ValueError("unknown legacy record")
            except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
                # A complete but invalid line is corruption, even at EOF.
                raise DataCorruption(f"invalid journal frame ending at byte {offset}") from exc
            expected_seq = seq + 1
            valid_bytes = offset
            if seq > start_seq:
                records.append((seq, record_type, body))
    if records and records[0][0] != start_seq + 1:
        raise DataCorruption(
            f"journal does not continue from sequence {start_seq}: "
            f"first replayed record is {records[0][0]}"
        )
    return _JournalScan(records, discarded, valid_bytes, total_bytes)


class _StateBuilder:
    def __init__(self):
        self.pages = {}
        self.segments = {}
        self.manifests = {}
        self.objects = {}
        self.groups = {}
        self.last_seq = 0

    def apply(self, seq: int, record_type: str, body: dict) -> None:
        self.last_seq = max(self.last_seq, seq)
        if record_type == "transaction":
            for entry in body["records"]:
                self.apply(seq, entry["type"], entry["body"])
        elif record_type == "page":
            page_version, storage = _page_from_json(body)
            self.pages[page_version.page_version_id] = (page_version, storage)
        elif record_type == "segment":
            segment = _segment_from_json(body)
            self.segments[segment.segment_version_id] = segment
        elif record_type == "segment_delta":
            segment = _segment_from_delta(body, self.segments, self.pages)
            self.segments[segment.segment_version_id] = segment
        elif record_type == "manifest":
            manifest = _manifest_from_json(body)
            self.manifests[manifest.manifest_id] = manifest
        elif record_type == "root":
            object_id = body["object_id"]
            if body.get("manifest_id") is None:
                self.objects.pop(object_id, None)
                return
            current = self.objects.get(object_id)
            group_id = current["group_id"] if current else None
            self.objects[object_id] = {
                "manifest_id": body["manifest_id"],
                "group_id": group_id,
            }
        elif record_type == "group":
            group_id = body["group_id"]
            if body.get("deleted"):
                self.groups.pop(group_id, None)
                for object_id, entry in self.objects.items():
                    if entry["group_id"] == group_id:
                        entry["group_id"] = None
                return
            record = _group_from_json(body)
            self.groups[group_id] = record
            for object_id in record.members:
                entry = self.objects.get(object_id)
                if entry is None:
                    raise DataCorruption(
                        f"journal group {group_id} references unknown object {object_id}"
                    )
                entry["group_id"] = group_id
        elif record_type == "drop":
            # GC reclaims a PageVersion only after journaling the drop, so a
            # recovery must not resurrect metadata for deleted backing data.
            for page_version_id in body["page_version_ids"]:
                self.pages.pop(page_version_id, None)
        else:
            raise DataCorruption(f"unknown journal record type {record_type!r}")

    def load_checkpoint(self, payload: dict) -> None:
        self.last_seq = int(payload.get("last_seq", 0))
        for item in payload.get("pages", ()):
            page_version, storage = _page_from_json(item)
            self.pages[page_version.page_version_id] = (page_version, storage)
        for item in payload.get("segments", ()):
            segment = _segment_from_json(item)
            self.segments[segment.segment_version_id] = segment
        for item in payload.get("manifests", ()):
            manifest = _manifest_from_json(item)
            self.manifests[manifest.manifest_id] = manifest
        for item in payload.get("objects", ()):
            self.objects[item["object_id"]] = {
                "manifest_id": item["manifest_id"],
                "group_id": item.get("group_id"),
            }
        for item in payload.get("groups", ()):
            record = _group_from_json(item)
            self.groups[record.group_id] = record

    def state(self) -> RecoveredState:
        return RecoveredState(
            pages=list(self.pages.values()),
            segments=list(self.segments.values()),
            manifests=list(self.manifests.values()),
            objects=[
                ObjectRecord(object_id, item["manifest_id"], item.get("group_id"))
                for object_id, item in self.objects.items()
            ],
            groups=list(self.groups.values()),
        )


def _fsync_file(path: Path) -> None:
    with open(path, "r+b") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    """Require directory durability on POSIX; never hide an I/O failure."""
    if os.name == "nt":
        # Python's POSIX directory-fsync interface is not available here.
        # Keep the journal rather than claiming a durable checkpoint reset.
        raise StorageFailure("durable directory checkpoint sync is unsupported on Windows")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise StorageFailure(f"cannot fsync checkpoint directory {path}: {exc}") from exc


def _validate_references(root: Path, builder: _StateBuilder) -> None:
    # Historical segment maps are needed during delta replay, but their
    # replaced payloads may already have been reclaimed. Validate only roots
    # that remain visible after the complete replay.
    roots = []
    for object_id, entry in builder.objects.items():
        roots.append((object_id, entry["manifest_id"]))
        group_id = entry["group_id"]
        if group_id is not None:
            group = builder.groups.get(group_id)
            if group is None or object_id not in group.members:
                raise DataCorruption("inconsistent recovered object/group binding")
    for group_id, group in builder.groups.items():
        for object_id, manifest_id in group.members.items():
            entry = builder.objects.get(object_id)
            if entry is None or entry["group_id"] != group_id:
                raise DataCorruption("inconsistent recovered group membership")
            roots.append((object_id, manifest_id))
    for object_id, manifest_id in roots:
        manifest = builder.manifests.get(manifest_id)
        if manifest is None or manifest.object_id != object_id:
            raise DataCorruption("missing or foreign recovered root Manifest")
        segment = builder.segments.get(manifest.segment_version_id)
        if segment is None:
            raise DataCorruption("missing recovered root SegmentVersion")
        descriptor = segment.require_descriptor()
        if len(segment.page_map) != descriptor.page_count:
            raise DataCorruption("incomplete recovered root PageMap")
        for key, version_id in segment.page_map.iter_entries():
            item = builder.pages.get(version_id)
            if item is None:
                raise DataCorruption("missing recovered root PageVersion")
            page = item[0]
            try:
                valid = (key.object_id == object_id and key == page.page_key
                         and page.dtype == descriptor.dtype
                         and page.valid_region == descriptor.page_valid_region(key.coordinate))
            except (ValueError, IndexError, TypeError) as exc:
                raise DataCorruption("invalid recovered root Page geometry") from exc
            if not valid:
                raise DataCorruption("invalid recovered root Page identity")
    missing = []
    for page_version, storage in builder.pages.values():
        if storage.get("kind") == "pack":
            path = root / "packs" / storage["file"]
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                missing.append(page_version.page_version_id)
                continue
            if int(storage["offset"]) + int(storage["length"]) > size:
                missing.append(page_version.page_version_id)
        else:
            path = root / "pages" / storage["file"]
            if not path.is_file():
                missing.append(page_version.page_version_id)
    if missing:
        raise DataCorruption(
            "recovered PageVersion(s) reference missing data: " + ", ".join(sorted(missing))
        )


def _remove_orphans(root: Path, builder: _StateBuilder) -> int:
    referenced_packs = set()
    referenced_pages = set()
    for _, storage in builder.pages.values():
        if storage.get("kind") == "pack":
            referenced_packs.add(storage["file"])
        else:
            referenced_pages.add(storage["file"])
    removed = 0
    for directory, referenced, suffix in (
        (root / "packs", referenced_packs, ".pack"),
        (root / "pages", referenced_pages, ".page"),
    ):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file():
                continue
            name = path.name
            if name.endswith(".tmp") or (name.endswith(suffix) and name not in referenced):
                path.unlink(missing_ok=True)
                removed += 1
    return removed
