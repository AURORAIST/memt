"""事务与版本查询；发布同时推进会话版本。"""


class TransactionRepository:
    def get_transaction(self, transaction_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM transactions WHERE id=?", (transaction_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_open_transaction(self, session_id):
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM transactions WHERE session_id=? AND status='open'",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def insert_transaction(self, tx_id, session_id, base_version, now):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO transactions(id, session_id, status, base_version, "
                "created_at, updated_at) VALUES(?,?,'open',?,?,?)",
                (tx_id, session_id, base_version, now, now),
            )

    def transition_transaction(self, tx_id, status, result_version, now):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE transactions SET status=?, result_version=?, updated_at=? "
                "WHERE id=?",
                (status, result_version, now, tx_id),
            )

    def bump_session_version(self, session_id, version, now):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE sessions SET version=?, last_active=? WHERE id=?",
                (version, now, session_id),
            )

    def begin_transaction(self, tx_id, session_id, base_version, now, principal):
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO transactions(id, session_id, status, base_version, "
                "created_at, updated_at) VALUES(?,?,'open',?,?,?)",
                (tx_id, session_id, base_version, now, now),
            )
            self._audit(conn, principal, "tx.begin", tx_id, session_id)

    def publish_transaction(self, tx_id, session_id, result_version, now, principal):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE transactions SET status='published', result_version=?, "
                "updated_at=? WHERE id=?",
                (result_version, now, tx_id),
            )
            conn.execute(
                "UPDATE sessions SET version=?, last_active=? WHERE id=?",
                (result_version, now, session_id),
            )
            self._audit(
                conn, principal, "tx.publish", tx_id, f"v{result_version}"
            )

    def abort_transaction(self, tx_id, session_id, now, principal):
        with self.connection(write=True) as conn:
            conn.execute(
                "UPDATE transactions SET status='aborted', result_version=NULL, "
                "updated_at=? WHERE id=?",
                (now, tx_id),
            )
            self._audit(conn, principal, "tx.abort", tx_id, session_id)
