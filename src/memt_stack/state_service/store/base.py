"""SQLite 连接、建表与审计。"""

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .schema import SCHEMA


class BaseStore:
    def __init__(self, path, clock=time.time):
        self.path = str(Path(path).expanduser())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.lock = threading.RLock()
        self._initialize()

    def _initialize(self):
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(snapshots)")
            }
            if "expires_at" not in columns:
                conn.execute("ALTER TABLE snapshots ADD COLUMN expires_at REAL")
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def connection(self, *, write=False):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        if write:
            conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -- 审计 -------------------------------------------------------------
    def audit(self, principal, action, target, detail=None):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO audit(ts, principal, action, target, detail) "
                "VALUES(?,?,?,?,?)",
                (self.clock(), principal, action, target, detail),
            )

    def _audit(self, conn, principal, action, target, detail=None):
        """在调用方已持有写事务时写审计，避免每次操作多次 fsync。"""
        conn.execute(
            "INSERT INTO audit(ts, principal, action, target, detail) "
            "VALUES(?,?,?,?,?)",
            (self.clock(), principal, action, target, detail),
        )

    def recent_audit(self, limit=100):
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT ts, principal, action, target, detail FROM audit "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
