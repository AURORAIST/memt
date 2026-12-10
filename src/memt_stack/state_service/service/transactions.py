"""事务 begin / publish / abort 与版本冲突检查。"""

import uuid

from ..errors import StateError, check_identifier


class TransactionOperations:
    def transaction(self, principal, session_id, request):
        session = self._owned_session(principal, session_id)
        with self.store.lock:
            self._require_lease(session_id, request.lease)
            now = self.clock()
            if request.action == "begin":
                if self.store.get_open_transaction(session_id) is not None:
                    raise StateError("session already has an open transaction", 409)
                tx_id = request.transaction_id or f"tx-{uuid.uuid4().hex[:16]}"
                check_identifier(tx_id, "transaction_id")
                if self.store.get_transaction(tx_id) is not None:
                    raise StateError("transaction already exists", 409)
                self.store.begin_transaction(
                    tx_id, session_id, session["version"], now, principal.id
                )
                return self.store.get_transaction(tx_id)

            if not request.transaction_id:
                raise StateError("transaction_id is required", 400)
            tx = self.store.get_transaction(request.transaction_id)
            if tx is None or tx["session_id"] != session_id:
                raise StateError("transaction not found", 404)

            if request.action == "publish":
                if tx["status"] == "published":
                    return tx
                if tx["status"] != "open":
                    raise StateError("transaction is not open", 409)
                base = tx["base_version"]
                if base != session["version"]:
                    raise StateError("version conflict; rebase required", 409)
                result = base + 1
                self.store.publish_transaction(
                    tx["id"], session_id, result, now, principal.id
                )
                return self.store.get_transaction(tx["id"])

            # abort
            if tx["status"] == "aborted":
                return tx
            if tx["status"] != "open":
                raise StateError("transaction is not open", 409)
            self.store.abort_transaction(tx["id"], session_id, now, principal.id)
            return self.store.get_transaction(tx["id"])
