"""控制面共享依赖：身份校验、对象查找与租约校验。"""

import secrets

from ..errors import StateError
from ..store import Store


class ServiceBase:
    def __init__(self, store: Store, clock=None):
        self.store = store
        self.clock = clock or store.clock

    # -- 身份与权限 -------------------------------------------------------
    @staticmethod
    def _is_admin(principal):
        return principal.role == "admin"

    def _require_user_access(self, principal, user_id):
        if not self._is_admin(principal) and principal.id != user_id:
            raise StateError("forbidden", 403)

    def _user(self, user_id):
        user = self.store.get_user(user_id)
        if user is None or user["status"] != "active":
            raise StateError("user not found", 404)
        return user

    def _session(self, session_id):
        session = self.store.get_session(session_id)
        if session is None:
            raise StateError("session not found", 404)
        return session

    def _owned_session(self, principal, session_id):
        session = self._session(session_id)
        self._require_user_access(principal, session["user_id"])
        return session

    def _require_lease(self, session_id, token):
        lease = self.store.get_lease(session_id)
        if lease is None or lease["expires_at"] <= self.clock():
            raise StateError("lease expired or missing", 409)
        if not isinstance(token, str) or not secrets.compare_digest(
            lease["token"], token
        ):
            raise StateError("lease token mismatch", 409)
        return lease
