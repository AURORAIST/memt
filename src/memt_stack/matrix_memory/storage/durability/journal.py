# 追加式 journal 与目录单写者锁。

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from ...errors import StorageFailure, StorageInUse
from .codecs import _canonical, _record_crc
from .config import SCHEMA_VERSION


class Journal:
    """Append-only JSON Lines log; one checksummed transaction per new line."""

    def __init__(self, path: Path, *, fsync: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fsync = fsync
        self.last_seq = 0
        self._stream = open(self.path, "ab", buffering=0)

    def append(self, records: Iterable[tuple[str, dict]]) -> int:
        entries = [{"type": kind, "body": body} for kind, body in records]
        seq = self.last_seq
        payload = b""
        if entries:
            seq += 1
            body = {"schema": SCHEMA_VERSION, "records": entries}
            frame = {"seq": seq, "type": "transaction", "body": body,
                     "crc": _record_crc(seq, "transaction", body)}
            payload = _canonical(frame) + b"\n"
        if payload:
            written = self._stream.write(payload)
            if written != len(payload):
                raise StorageFailure(
                    f"short journal write: {written} of {len(payload)} bytes"
                )
            self._stream.flush()
            if self._fsync:
                os.fsync(self._stream.fileno())
        self.last_seq = seq
        return seq

    @property
    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except FileNotFoundError:
            return 0

    def truncate(self, size: int) -> None:
        """Drop an invalid tail so later appends stay readable.

        The append handle keeps writing at the new end of the file. If this
        fails the journal keeps a corrupt tail, and every record appended
        afterwards would be buried behind it, so callers must treat storage as
        unusable rather than appending anyway.
        """
        try:
            self._stream.truncate(size)
            self._stream.seek(0, os.SEEK_END)
            self._stream.flush()
            if self._fsync:
                os.fsync(self._stream.fileno())
        except OSError as exc:
            raise StorageFailure(
                f"cannot truncate corrupted journal tail to {size} bytes: {exc}"
            ) from exc

    def reset(self) -> None:
        """Drop checkpointed records but keep the global sequence counter."""
        self._stream.close()
        self._stream = open(self.path, "wb", buffering=0)
        if self._fsync:
            os.fsync(self._stream.fileno())

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()


class _DirectoryLock:
    """Single-writer guard; rejects a second Runtime on the same directory."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._handle = None

    def acquire(self) -> None:
        handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise StorageInUse(
                f"storage directory is already in use: {self.path.parent}"
            ) from exc
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()
