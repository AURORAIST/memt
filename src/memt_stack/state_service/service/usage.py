"""用量、全局统计与审计查询。"""

from ..errors import StateError


class UsageOperations:
    def usage(self, principal, user_id):
        self._require_user_access(principal, user_id)
        user = self._user(user_id)
        return {
            "user_id": user_id,
            "usage": self.store.usage(user_id),
            "quotas": {
                "max_sessions": user["max_sessions"],
                "max_resident_bytes": user["max_resident_bytes"],
                "max_snapshots": user["max_snapshots"],
                "max_snapshot_bytes": user["max_snapshot_bytes"],
            },
        }

    def stats(self, principal):
        if not self._is_admin(principal):
            raise StateError("admin role required", 403)
        return {
            "counts": self.store.global_stats(),
            "users": [
                {
                    "user_id": user["id"],
                    "usage": self.store.usage(user["id"]),
                }
                for user in self.store.list_users()
            ],
        }

    def audit_log(self, principal, limit=100):
        if not self._is_admin(principal):
            raise StateError("admin role required", 403)
        return {"events": self.store.recent_audit(limit)}
