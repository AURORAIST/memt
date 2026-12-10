# Pack 文件抽象：长生命周期读句柄、包元数据与只读占位 writer。

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Lock, RLock
from typing import Optional


class _PackReader:
    """Long-lived read handle for one append-only pack file.

    Packs are immutable once sealed, so one descriptor plus ``os.pread`` gives
    stateless positional reads without an ``open``/``seek``/``close`` per Page.
    ``close`` waits for in-flight readers so callers can unlink on Windows.
    """

    __slots__ = ("path", "fd", "size", "token", "_active", "_closing",
                 "_condition", "_io_lock")

    def __init__(self, path: Path):
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            stat = os.fstat(fd)
        except BaseException:
            os.close(fd)
            raise
        self.path = path
        self.fd = fd
        self.size = int(stat.st_size)
        self.token = (stat.st_mtime_ns, stat.st_ctime_ns, self.size)
        self._active = 0
        self._closing = False
        self._condition = Condition()
        self._io_lock = Lock()

    def read_at(self, offset: int, length: int) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(self.fd, length, offset)
        with self._io_lock:
            os.lseek(self.fd, offset, os.SEEK_SET)
            chunks = []
            remaining = length
            while remaining:
                chunk = os.read(self.fd, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
        if len(chunks) == 1:
            return chunks[0]
        return b"".join(chunks)

    def lease(self) -> "_PackReader":
        with self._condition:
            if self._closing or self.fd < 0:
                raise FileNotFoundError(str(self.path))
            self._active += 1
        return self

    def __enter__(self) -> "_PackReader":
        return self

    def __exit__(self, *exc_info) -> bool:
        with self._condition:
            self._active -= 1
            if self._active == 0:
                self._condition.notify_all()
        return False

    def close(self) -> None:
        with self._condition:
            self._closing = True
            while self._active:
                self._condition.wait()
            fd, self.fd = self.fd, -1
        if fd >= 0:
            os.close(fd)


@dataclass
class _PagePack:
    path: Path
    writer: object
    size: int = 0
    published_refs: int = 0
    owned: bool = True
    readable: bool = True
    reader: Optional[_PackReader] = None
    reader_opens: int = field(default=0, compare=False)
    _reader_lock: object = field(default_factory=RLock, repr=False, compare=False)
    tenant_id: str | None = None
    backing_tickets: list = field(default_factory=list, repr=False, compare=False)
    reservation_ticket: object = field(default=None, repr=False, compare=False)

    def open_reader(self) -> _PackReader:
        if not self.readable:
            raise FileNotFoundError(str(self.path))
        with self._reader_lock:
            if not self.readable:
                raise FileNotFoundError(str(self.path))
            if self.reader is None:
                self.reader = _PackReader(self.path)
                self.reader_opens += 1
            return self.reader

    def close_reader(self) -> None:
        with self._reader_lock:
            reader, self.reader = self.reader, None
        if reader is not None:
            reader.close()


class _ClosedWriter:
    """Placeholder for a recovered pack that is only ever read."""

    closed = True

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class PackExtent:
    pack: _PagePack
    offset: int
    length: int
    shape: tuple[int, ...]
    dtype: str
    checksum: str


@dataclass(frozen=True, eq=False)
class PayloadReservation:
    """Opaque, process-local capacity entitlement for one staging pack.

    This protects the managed payload-byte budget, not filesystem free space.
    """
    transaction_id: str
    _store_id: object = field(repr=False)
    _pack_path: Path = field(repr=False)
