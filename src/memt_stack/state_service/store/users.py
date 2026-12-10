"""用户目录查询。"""


class UserRepository:
    def insert_user(self, user_id, quotas, created_at):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO users(id, max_sessions, max_resident_bytes, "
                "max_snapshots, max_snapshot_bytes, created_at) VALUES(?,?,?,?,?,?)",
                (
                    user_id,
                    quotas["max_sessions"],
                    quotas["max_resident_bytes"],
                    quotas["max_snapshots"],
                    quotas["max_snapshot_bytes"],
                    created_at,
                ),
            )

    def get_user(self, user_id):
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(row) if row else None

    def list_users(self):
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]

    def delete_user(self, user_id):
        with self.connection(write=True) as conn:
            conn.execute("DELETE FROM users WHERE id=?", (user_id,))
