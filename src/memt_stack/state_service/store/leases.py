"""租约查询；epoch 与租约写入合并为单事务。"""


class LeaseRepository:
    def get_lease(self, session_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM leases WHERE session_id=?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def bump_session_epoch(self, session_id):
        """会话级 fencing epoch，只增不减；租约释放后再次获取仍继续递增。"""
        with self.connection(write=True) as conn:
            row = conn.execute(
                "SELECT epoch FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
            if row is None:
                return 0
            epoch = int(row["epoch"]) + 1
            conn.execute(
                "UPDATE sessions SET epoch=? WHERE id=?", (epoch, session_id)
            )
        return epoch

    def put_lease(self, session_id, token, epoch, holder, expires_at):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO leases(session_id, token, epoch, holder, expires_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(session_id) DO UPDATE SET "
                "token=excluded.token, epoch=excluded.epoch, holder=excluded.holder, "
                "expires_at=excluded.expires_at",
                (session_id, token, epoch, holder, expires_at),
            )

    def touch_lease(self, session_id, expires_at):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE leases SET expires_at=? WHERE session_id=?",
                (expires_at, session_id),
            )

    def delete_lease(self, session_id):
        with self.connection(write=True) as conn:
            conn.execute("DELETE FROM leases WHERE session_id=?", (session_id,))

    def acquire_lease(self, session_id, token, holder, expires_at, principal, detail=None):
        """递增 epoch、写租约、写审计合并为一个事务。"""
        with self.connection(write=True) as conn:
            row = conn.execute(
                "SELECT epoch FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
            if row is None:
                return 0
            epoch = int(row["epoch"]) + 1
            conn.execute(
                "UPDATE sessions SET epoch=? WHERE id=?", (epoch, session_id)
            )
            conn.execute(
                "INSERT INTO leases(session_id, token, epoch, holder, expires_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(session_id) DO UPDATE SET "
                "token=excluded.token, epoch=excluded.epoch, holder=excluded.holder, "
                "expires_at=excluded.expires_at",
                (session_id, token, epoch, holder, expires_at),
            )
            self._audit(conn, principal, "lease.acquire", session_id, detail)
        return epoch

    def renew_lease(self, session_id, expires_at, principal):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE leases SET expires_at=? WHERE session_id=?",
                (expires_at, session_id),
            )
            self._audit(conn, principal, "lease.renew", session_id)

    def release_lease(self, session_id, principal):
        with self.connection(write=True) as conn:
            conn.execute("DELETE FROM leases WHERE session_id=?", (session_id,))
            self._audit(conn, principal, "lease.release", session_id)
