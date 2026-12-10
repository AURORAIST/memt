# DurabilityManager：写路径、恢复编排与 checkpoint 流程。

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path

from ...errors import DataCorruption, StorageFailure
from .codecs import (
    _canonical,
    _segment_delta_body,
    group_body,
    manifest_body,
    object_body,
    page_body,
    segment_body,
)
from .config import (
    CHECKPOINT_CORRUPTED,
    CHECKPOINT_NAME,
    CHECKPOINT_UNSUPPORTED_VERSION,
    CHECKPOINT_VALID,
    READABLE_CHECKPOINT_SCHEMAS,
    SCHEMA_VERSION,
    RecoveryReport,
    StorageConfig,
)
from .journal import Journal, _DirectoryLock
from .recovery import (
    _fsync_directory,
    _read_checkpoint,
    _read_journal,
    _remove_orphans,
    _StateBuilder,
    _validate_references,
)


class DurabilityManager:
    """Owns the directory lock, journal, checkpoint and recovery for one Runtime."""

    def __init__(self, config: StorageConfig):
        if not isinstance(config, StorageConfig):
            raise TypeError("config must be a StorageConfig")
        if config.directory is None:
            raise ValueError("durable storage requires a directory")
        self.config = config
        self.root = Path(config.directory)
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("journal", "packs", "pages"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self._lock = _DirectoryLock(self.root / "runtime.lock")
        self._lock.acquire()
        try:
            self.journal = Journal(
                self.root / "journal" / "log", fsync=config.fsync
            )
        except BaseException:
            self._lock.release()
            raise
        self.crashed = False
        self.discarded_records = 0
        self.truncated_journal_bytes = 0
        self.last_seq = 0

    # -- write path ------------------------------------------------------- #

    def _fire(self, point: str) -> None:
        hook = self.config.fault_hook
        if hook is None:
            return
        try:
            hook(point)
        except BaseException:
            # A simulated crash must not unwind on-disk state: leave the
            # journal and data files exactly as the crash left them.
            self.crashed = True
            raise

    def record(
        self,
        disk_store,
        *,
        pages=(),
        segments=(),
        segment_delta_bases=None,
        manifests=(),
        roots=(),
        groups=(),
        deleted_group_ids=(),
        drops=(),
        page_locations=(),
        fsync_data: bool = True,
    ) -> None:
        """Persist one atomic unit: data fsync, then one journal append."""
        if self.crashed:
            raise StorageFailure("durable storage crashed and cannot accept writes")
        if fsync_data:
            disk_store.flush_durable()
        self._fire("before_journal_write")
        records = []
        pages = tuple(pages)
        for page_version in pages:
            storage = disk_store.storage_info(page_version.page_version_id)
            if storage is None:
                raise StorageFailure(
                    f"no durable location for PageVersion {page_version.page_version_id}"
                )
            records.append(("page", page_body(page_version, storage)))
        for page_version, storage in page_locations:
            # Used by pack compaction: the new location is journaled before the
            # old pack is deleted.
            records.append(("page", page_body(page_version, storage)))
        for segment in segments:
            base_id = (segment_delta_bases or {}).get(segment.segment_version_id)
            if base_id is None:
                records.append(("segment", segment_body(segment)))
            else:
                records.append(("segment_delta", _segment_delta_body(segment, base_id, pages)))
        for manifest in manifests:
            records.append(("manifest", manifest_body(manifest)))
        for object_id, manifest_id in roots:
            records.append(("root", {"object_id": object_id, "manifest_id": manifest_id}))
        for record in groups:
            records.append(("group", group_body(record)))
        for group_id in deleted_group_ids:
            records.append(
                ("group", {"group_id": group_id, "deleted": True})
            )
        if drops:
            records.append(("drop", {"page_version_ids": list(drops)}))
        try:
            self.last_seq = self.journal.append(records)
        except BaseException:
            # A partial append leaves a tail of unknown length. Nothing may be
            # appended behind it until recovery repairs the file.
            self.crashed = True
            raise
        self._fire("after_journal_fsync")

    # -- recovery --------------------------------------------------------- #

    def recover(self):
        builder = _StateBuilder()
        status, checkpoint = _read_checkpoint(self.root)
        if status == CHECKPOINT_CORRUPTED:
            self.crashed = True
            raise DataCorruption(
                f"durable checkpoint {self.root / CHECKPOINT_NAME} is corrupted; "
                "refusing to open an empty Runtime over lost state"
            )
        if status == CHECKPOINT_UNSUPPORTED_VERSION:
            self.crashed = True
            raise DataCorruption(
                f"durable checkpoint schema {checkpoint.get('schema')} is not "
                f"supported by this build (readable: {sorted(READABLE_CHECKPOINT_SCHEMAS)})"
            )
        if status == CHECKPOINT_VALID:
            builder.load_checkpoint(checkpoint)
        scan = _read_journal(self.journal.path, start_seq=builder.last_seq)
        records = scan.records
        for seq, record_type, body in records:
            builder.apply(seq, record_type, body)
        if not records:
            builder.last_seq = max(
                builder.last_seq,
                self.journal.last_seq,
            )
        else:
            builder.last_seq = max(builder.last_seq, records[-1][0])
        _validate_references(self.root, builder)
        # Only modify stale files or the journal after successful validation.
        (self.root / (CHECKPOINT_NAME + ".tmp")).unlink(missing_ok=True)
        if scan.valid_bytes < scan.total_bytes:
            self._repair_journal(scan.valid_bytes, scan.total_bytes)
        orphans = 0
        if self.config.remove_orphans:
            orphans = _remove_orphans(self.root, builder)
        self.discarded_records = scan.discarded
        self.last_seq = builder.last_seq
        self.journal.last_seq = builder.last_seq
        report = RecoveryReport(
            replayed_records=len(records),
            discarded_records=scan.discarded,
            orphans_removed=orphans,
            last_seq=builder.last_seq,
            checkpoint_loaded=status == CHECKPOINT_VALID,
        )
        return builder.state(), report

    def _repair_journal(self, valid_bytes: int, total_bytes: int) -> None:
        """Cut an invalid journal tail so subsequent appends remain readable."""
        self.truncated_journal_bytes += total_bytes - valid_bytes
        try:
            self.journal.truncate(valid_bytes)
        except StorageFailure:
            self.crashed = True
            raise

    # -- checkpoint ------------------------------------------------------- #

    def checkpoint(self, runtime) -> None:
        if self.crashed:
            return
        if self.config.fsync and os.name == "nt":
            # Retain the authoritative journal; no unsafe checkpoint reset.
            return
        payload = {
            "schema": SCHEMA_VERSION,
            "last_seq": self.last_seq,
            "objects": [object_body(item) for item in runtime.object_store.all()],
            "groups": [group_body(item) for item in runtime.group_store.all()],
            "segments": [
                segment_body(item) for item in runtime.manifest_store.all_segments()
            ],
            "manifests": [
                manifest_body(item) for item in runtime.manifest_store.all_manifests()
            ],
            "pages": [],
        }
        for page_version in runtime.page_version_store.all():
            storage = runtime.disk_store.storage_info(page_version.page_version_id)
            if storage is None:
                raise StorageFailure(
                    f"no durable location for PageVersion {page_version.page_version_id}"
                )
            payload["pages"].append(page_body(page_version, storage))
        payload["crc"] = sha256(_canonical(payload)).hexdigest()
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

        temporary = self.root / (CHECKPOINT_NAME + ".tmp")
        with open(temporary, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            if self.config.fsync:
                os.fsync(stream.fileno())
        os.replace(temporary, self.root / CHECKPOINT_NAME)
        if self.config.fsync:
            _fsync_directory(self.root)
        self.journal.reset()

    def maybe_checkpoint(self, runtime) -> bool:
        if self.crashed or (self.config.fsync and os.name == "nt"):
            return False
        if self.journal.size <= self.config.checkpoint_bytes:
            return False
        self.checkpoint(runtime)
        return True

    @property
    def journal_bytes(self) -> int:
        return self.journal.size

    def close(self) -> None:
        try:
            self.journal.close()
        finally:
            self._lock.release()
