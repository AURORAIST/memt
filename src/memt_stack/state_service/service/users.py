"""用户创建、查询、删除与配额校验。"""

import uuid

from ..errors import StateError, check_identifier


class UserOperations:
    def create_user(self, principal, request):
        if not self._is_admin(principal):
            raise StateError("admin role required", 403)
        user_id = request.user_id or f"u-{uuid.uuid4().hex[:16]}"
        check_identifier(user_id, "user_id")
        if self.store.get_user(user_id) is not None:
            raise StateError("user already exists", 409)
        quotas = {
            "max_sessions": request.max_sessions,
            "max_resident_bytes": request.max_resident_bytes,
            "max_snapshots": request.max_snapshots,
            "max_snapshot_bytes": request.max_snapshot_bytes,
        }
        self.store.insert_user(user_id, quotas, self.clock())
        self.store.audit(principal.id, "user.create", user_id, str(quotas))
        return {**self.store.get_user(user_id), **quotas}

    def get_user(self, principal, user_id):
        self._require_user_access(principal, user_id)
        return self._user(user_id)

    def list_users(self, principal):
        if not self._is_admin(principal):
            raise StateError("admin role required", 403)
        return {"users": self.store.list_users()}

    def delete_user(self, principal, user_id, force=False):
        if not self._is_admin(principal):
            raise StateError("admin role required", 403)
        self._user(user_id)
        active = self.store.count_active_sessions(user_id)
        if active and not force:
            raise StateError("user still has active sessions; use force=true", 409)
        self.store.delete_user(user_id)
        self.store.audit(principal.id, "user.delete", user_id, f"force={force}")
        return {"deleted": True, "sessions": active}
