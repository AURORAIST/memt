"""快照目录：登记、查询、删除与过期回收。"""

import uuid

from ..errors import StateError, check_identifier


class SnapshotOperations:
    def create_snapshot(self, principal, session_id, request):
        session = self._owned_session(principal, session_id)
        with self.store.lock:
            self._require_lease(session_id, request.lease)
            user = self._user(session["user_id"])
            count, total = self.store.snapshot_totals(session["user_id"])
            if user["max_snapshots"] and count >= user["max_snapshots"]:
                raise StateError("snapshot count quota exceeded", 429)
            if (
                user["max_snapshot_bytes"]
                and total + request.bytes > user["max_snapshot_bytes"]
            ):
                raise StateError("snapshot byte quota exceeded", 429)
            snapshot_id = request.snapshot_id or f"snap-{uuid.uuid4().hex[:16]}"
            check_identifier(snapshot_id, "snapshot_id")
            version = session["version"] if request.version is None else request.version
            now = self.clock()
            expires_at = None if request.ttl is None else now + request.ttl
            try:
                self.store.insert_snapshot(
                    session_id,
                    snapshot_id,
                    version,
                    request.bytes,
                    request.content_hash,
                    request.tier,
                    now,
                    expires_at,
                )
            except Exception as exc:  # 主键冲突
                if "UNIQUE" in str(exc).upper():
                    raise StateError("snapshot already exists", 409) from exc
                raise
            self.store.audit(
                principal.id, "snapshot.create", snapshot_id, f"v{version}"
            )
            return {
                "session_id": session_id,
                "id": snapshot_id,
                "version": version,
                "bytes": request.bytes,
                "content_hash": request.content_hash,
                "tier": request.tier,
                "expires_at": expires_at,
            }

    def list_snapshots(self, principal, session_id):
        self._owned_session(principal, session_id)
        return {"snapshots": self.store.list_snapshots(session_id)}

    def get_snapshot(self, principal, session_id, snapshot_id):
        self._owned_session(principal, session_id)
        snapshot = self.store.get_snapshot(session_id, snapshot_id)
        if snapshot is None:
            raise StateError("snapshot not found", 404)
        return snapshot

    def prune(self, principal):
        """Reclaim expired snapshots that no lease or current version references."""
        if not self._is_admin(principal):
            raise StateError("admin role required", 403)
        with self.store.lock:
            deleted = self.store.prune_snapshots(self.clock())
            if deleted:
                self.store.audit(
                    principal.id, "snapshot.prune", "*", str(len(deleted))
                )
            return {"deleted": deleted, "count": len(deleted)}

    def delete_snapshot(self, principal, session_id, snapshot_id, lease):
        self._owned_session(principal, session_id)
        with self.store.lock:
            self._require_lease(session_id, lease)
            if not self.store.delete_snapshot(session_id, snapshot_id):
                raise StateError("snapshot not found", 404)
            self.store.audit(
                principal.id, "snapshot.delete", snapshot_id, session_id
            )
            return {"deleted": True}
