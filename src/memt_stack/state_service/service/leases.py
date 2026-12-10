"""租约获取、续期与释放；epoch 单调递增。"""

import uuid

from ..errors import StateError


class LeaseOperations:
    def lease(self, principal, session_id, request):
        self._owned_session(principal, session_id)
        with self.store.lock:
            now = self.clock()
            current = self.store.get_lease(session_id)
            active = current is not None and current["expires_at"] > now
            if request.action == "acquire":
                if active and not request.force:
                    raise StateError("session already has an active lease", 409)
                token = uuid.uuid4().hex
                expires_at = now + request.ttl
                epoch = self.store.acquire_lease(
                    session_id,
                    token,
                    request.holder,
                    expires_at,
                    principal.id,
                    token if not request.force else f"force:{token}",
                )
                return {
                    "session_id": session_id,
                    "token": token,
                    "epoch": epoch,
                    "expires_at": expires_at,
                }
            if request.action == "renew":
                self._require_lease(session_id, request.token)
                expires_at = now + request.ttl
                self.store.renew_lease(session_id, expires_at, principal.id)
                return {
                    "session_id": session_id,
                    "token": request.token,
                    "epoch": current["epoch"],
                    "expires_at": expires_at,
                }
            # release
            self._require_lease(session_id, request.token)
            self.store.release_lease(session_id, principal.id)
            return {
                "session_id": session_id,
                "token": request.token,
                "epoch": current["epoch"],
                "expires_at": None,
            }
