"""Local user-to-snapshot pointers; experimental identities, not authentication."""

import fcntl
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path


class UserMemory:
    def __init__(self, root, user, url, identity):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", user):
            raise ValueError(
                "--user requires 1–64 ASCII letters, digits, '.', '_' or '-'; start with a letter/digit"
            )
        self.metadata = {"user": user, "url": url.rstrip("/"), "identity": identity}
        scope = hashlib.sha256(
            json.dumps(self.metadata, sort_keys=True).encode()
        ).hexdigest()
        self.directory = Path(root).expanduser() / scope
        self.path = self.directory / "memory.json"

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.directory / "memory.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(
                    "This user is already open with the same local state directory"
                ) from error
            try:
                yield self
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def snapshot(self):
        if not self.path.exists():
            return None
        pointer = json.loads(self.path.read_text())
        if any(pointer.get(key) != value for key, value in self.metadata.items()):
            raise ValueError("User snapshot metadata mismatch")
        snapshot = pointer.get("snapshot")
        if not isinstance(snapshot, str) or not snapshot:
            raise ValueError("Invalid user snapshot pointer")
        return snapshot

    def save(self, session):
        # A fresh server-side file preserves the last confirmed snapshot if
        # export/publication fails. Never replay an uncertain transaction here.
        snapshot = session.save_state()["path"]
        pointer = {**self.metadata, "snapshot": snapshot}
        descriptor, temporary = tempfile.mkstemp(dir=self.directory, prefix=".memory-")
        try:
            with os.fdopen(descriptor, "w") as stream:
                json.dump(pointer, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return snapshot
