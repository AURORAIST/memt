"""用量与全局统计。"""


class StatsRepository:
    def usage(self, user_id):
        with self.connection() as conn:
            sessions = conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(resident_bytes),0) AS resident "
                "FROM sessions WHERE user_id=? AND status='active'",
                (user_id,),
            ).fetchone()
            leases = conn.execute(
                "SELECT COUNT(*) AS n FROM leases l JOIN sessions s ON s.id=l.session_id "
                "WHERE s.user_id=? AND l.expires_at > ?",
                (user_id, self.clock()),
            ).fetchone()
            open_tx = conn.execute(
                "SELECT COUNT(*) AS n FROM transactions t "
                "JOIN sessions s ON s.id=t.session_id "
                "WHERE s.user_id=? AND t.status='open'",
                (user_id,),
            ).fetchone()
        snapshots, snapshot_bytes = self.snapshot_totals(user_id)
        return {
            "sessions": int(sessions["n"]),
            "resident_bytes": int(sessions["resident"]),
            "active_leases": int(leases["n"]),
            "open_transactions": int(open_tx["n"]),
            "snapshots": snapshots,
            "snapshot_bytes": snapshot_bytes,
        }

    def global_stats(self):
        with self.connection() as conn:
            counts = {}
            for table in ("users", "sessions", "leases", "transactions", "snapshots"):
                counts[table] = int(
                    conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
                )
        return counts
