"""快照目录查询、配额统计与安全 GC。"""


class SnapshotRepository:
    def insert_snapshot(
        self, session_id, snapshot_id, version, size, digest, tier, now, expires_at=None
    ):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO snapshots(session_id, id, version, bytes, content_hash, "
                "tier, created_at, expires_at) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, snapshot_id, version, size, digest, tier, now, expires_at),
            )

    def get_snapshot(self, session_id, snapshot_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM snapshots WHERE session_id=? AND id=?",
                (session_id, snapshot_id),
            ).fetchone()
        return dict(row) if row else None

    def list_snapshots(self, session_id):
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshots WHERE session_id=? ORDER BY created_at",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_snapshot(self, session_id, snapshot_id):
        with self.connection(write=True) as conn:
            cursor = conn.execute(
                "DELETE FROM snapshots WHERE session_id=? AND id=?",
                (session_id, snapshot_id),
            )
            return cursor.rowcount > 0

    def prune_snapshots(self, now):
        """Delete expired snapshots unless a lease or the current version holds them."""
        with self.connection(write=True) as conn:
            rows = conn.execute(
                "SELECT s.session_id, s.id, s.version, s.bytes FROM snapshots s "
                "JOIN sessions x ON x.id=s.session_id "
                "LEFT JOIN leases l ON l.session_id=s.session_id AND l.expires_at>? "
                "WHERE s.expires_at IS NOT NULL AND s.expires_at<=? "
                "AND l.session_id IS NULL AND s.version!=x.version",
                (now, now),
            ).fetchall()
            if rows:
                conn.executemany(
                    "DELETE FROM snapshots WHERE session_id=? AND id=?",
                    [(row["session_id"], row["id"]) for row in rows],
                )
        return [dict(row) for row in rows]

    def snapshot_totals(self, user_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(s.bytes), 0) AS total "
                "FROM snapshots s JOIN sessions x ON x.id=s.session_id "
                "WHERE x.user_id=?",
                (user_id,),
            ).fetchone()
        return int(row["n"]), int(row["total"])
