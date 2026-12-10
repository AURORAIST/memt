# KV 副本路径与“已跳过”标记；标记同时落在内存 LRU 与磁盘 sidecar。

"""KV copy paths and skip markers."""

import os
from collections import OrderedDict
from pathlib import Path

from memt_stack.inference.runtime.config import MAX_SNAPSHOT_NAME_LENGTH

KV_FORMAT = "memt-session-kv-v1"
# Sessions whose latest eviction skipped KV by policy or retention cap. Only
# these restores must fall back to memory-only; a session that simply had no KV
# yet (evicted before its first turn) must keep its native session. The set is
# bounded because an id is only needed until its next restore attempt.
_DROPPED = OrderedDict()
_DROPPED_LIMIT = 1024


def _kv_root(directory, rank):
    return Path(directory).resolve() / "kv" / f"rank-{rank}"


def kv_path(directory, session, rank):
    """Absolute path of ``session``'s KV copy, or ``None`` when unusable."""
    if not directory or not isinstance(session, str):
        return None
    if not session or len(session) > MAX_SNAPSHOT_NAME_LENGTH:
        return None
    if any(
        character not in "._-" and not character.isalnum() for character in session
    ):
        return None
    return _kv_root(directory, rank) / f"{session}.kv"


def _marker_path(directory, session, rank):
    """Sidecar recording a policy/cap skip across a process restart."""
    return _kv_root(directory, rank) / f"{session}.dropped"


def _remember_dropped(session, directory=None, rank=None):
    _DROPPED[session] = None
    _DROPPED.move_to_end(session)
    while len(_DROPPED) > _DROPPED_LIMIT:
        _DROPPED.popitem(last=False)
    path = _marker_path(directory, session, rank) if directory else None
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(KV_FORMAT, encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        # Losing the marker only downgrades a restart to a cold KV attempt;
        # the in-process set still drives this run.
        pass


def dropped(session, directory=None, rank=None):
    """Whether the latest eviction of ``session`` skipped KV."""
    if session in _DROPPED:
        return True
    if directory:
        try:
            return _marker_path(directory, session, rank).is_file()
        except OSError:
            return False
    return False


def forget_dropped(session, directory=None, rank=None):
    """Forget a skip once it has been consumed or superseded."""
    _DROPPED.pop(session, None)
    if directory:
        try:
            _marker_path(directory, session, rank).unlink(missing_ok=True)
        except OSError:
            pass
