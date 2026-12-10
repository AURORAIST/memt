"""会话目录查询。"""


class SessionRepository:
    def insert_session(self, session_id, user_id, model_identity, node_id, created_at):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO sessions(id, user_id, model_identity, node_id, "
                "created_at, last_active) VALUES(?,?,?,?,?,?)",
                (session_id, user_id, model_identity, node_id, created_at, created_at),
            )

    def get_session(self, session_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_sessions(self, user_id):
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE user_id=? ORDER BY created_at",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_active_sessions(self, user_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM sessions WHERE user_id=? AND status='active'",
                (user_id,),
            ).fetchone()
        return int(row["n"])

    def delete_session(self, session_id):
        with self.connection(write=True) as conn:
            conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def update_session_state(self, session_id, *, resident_bytes, node_id, now):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE sessions SET resident_bytes=?, node_id=COALESCE(?, node_id), "
                "last_active=? WHERE id=?",
                (resident_bytes, node_id, now, session_id),
            )
