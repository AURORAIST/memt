"""会话创建、重附着、查询与删除。"""

import uuid

from ..errors import StateError, check_identifier


class SessionOperations:
    def create_session(self, principal, user_id, request):
        self._require_user_access(principal, user_id)
        user = self._user(user_id)
        session_id = request.session_id or f"s-{uuid.uuid4().hex[:16]}"
        check_identifier(session_id, "session_id")
        with self.store.lock:
            existing = self.store.get_session(session_id)
            if existing is not None:
                return self._attach_session(
                    principal, user_id, session_id, request, existing
                )
            if self.store.count_active_sessions(user_id) >= user["max_sessions"]:
                raise StateError("session quota exceeded", 429)
            now = self.clock()
            self.store.insert_session(
                session_id, user_id, request.model_identity, request.node_id, now
            )
            self.store.audit(principal.id, "session.create", session_id, user_id)
            return {**self.store.get_session(session_id), "attached": False}

    def _attach_session(self, principal, user_id, session_id, request, existing):
        """同一 session id 重新附着：节点重启后复用目录记录，不新建、不占配额。"""
        if (
            existing["user_id"] != user_id
            or existing["model_identity"] != request.model_identity
        ):
            raise StateError("session identity conflict", 409)
        if existing["status"] != "active":
            raise StateError("session is not active", 409)
        lease = self.store.get_lease(session_id)
        if lease is not None and lease["expires_at"] > self.clock():
            # 同一节点重启时旧进程的租约仍可能在 TTL 内；节点侧本地会话已空，
            # 该租约必然是孤儿，允许附着，随后 acquire 会走 force 接管并递增 epoch。
            same_node = request.node_id is not None and lease["holder"] == request.node_id
            if not same_node:
                raise StateError("session has an active lease", 409)
        self.store.audit(principal.id, "session.attach", session_id, user_id)
        return {**existing, "attached": True}

    def get_session(self, principal, session_id):
        return self._owned_session(principal, session_id)

    def delete_session(self, principal, session_id, force=False):
        session = self._owned_session(principal, session_id)
        if not force and self.store.get_lease(session_id) is not None:
            raise StateError("session has a lease; release it first", 409)
        self.store.delete_session(session_id)
        self.store.audit(
            principal.id, "session.delete", session_id, session["user_id"]
        )
        return {"deleted": True}
