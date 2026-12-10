# 存储层通用工具：目录 fsync 与内容校验和。

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

import numpy as np


def _fsync_directory(path: Path) -> None:
    """Persist directory-entry changes on POSIX filesystems.

    Fsyncing a newly written file does not make its name durable across a
    power loss; the containing directory must also be synced after create or
    rename. Windows does not expose the same directory-fsync contract here.
    """
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def content_checksum(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return sha256(memoryview(contiguous).cast("B") if contiguous.nbytes else b"").hexdigest()
