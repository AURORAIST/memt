"""Control-plane HTTP/JSON client (standard library only)."""

import json
import os
import urllib.error
import urllib.request

from .config import API_KEY_ENV, MODE_ENV, URL_ENV
from .errors import AgentError, ControlPlaneUnavailable


class ControlPlaneClient:
    """Control-plane HTTP/JSON client (standard library only)."""

    def __init__(self, base_url, api_key, *, timeout=10.0, transport=None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    @classmethod
    def from_environment(cls, *, environment=None):
        environment = os.environ if environment is None else environment
        url = environment.get(URL_ENV, "").strip()
        key = environment.get(API_KEY_ENV, "").strip()
        if not url or not key:
            raise ValueError(
                f"{MODE_ENV}=service requires {URL_ENV} and {API_KEY_ENV}"
            )
        return cls(url, key)

    def _call(self, method, path, payload=None):
        if self._transport is not None:
            return self._transport(method, path, payload)
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            body = error.read().decode(errors="replace")
            message = f"{method} {path} failed: {error.code} {body}"
            # 5xx is the control plane failing, not a decision about this call.
            if error.code >= 500:
                raise ControlPlaneUnavailable(message, status=error.code) from error
            raise AgentError(message, status=error.code) from error
        except (OSError, ValueError) as error:
            raise ControlPlaneUnavailable(f"{method} {path} failed: {error}") from error

    def create_session(self, user_id, model_identity, *, session_id=None, node_id=None):
        payload = {"model_identity": model_identity}
        if session_id is not None:
            payload["session_id"] = session_id
        if node_id is not None:
            payload["node_id"] = node_id
        return self._call("POST", f"/v1/users/{user_id}/sessions", payload)

    def delete_session(self, session_id, *, force=False):
        suffix = "?force=true" if force else ""
        return self._call("DELETE", f"/v1/sessions/{session_id}{suffix}")

    def lease(
        self, session_id, action, *, ttl=30.0, token=None, holder=None, force=False
    ):
        payload = {"action": action, "ttl": ttl}
        if token is not None:
            payload["token"] = token
        if holder is not None:
            payload["holder"] = holder
        if force:
            payload["force"] = True
        return self._call("POST", f"/v1/sessions/{session_id}/lease", payload)

    def transaction(self, session_id, action, lease, *, transaction_id=None):
        payload = {"action": action, "lease": lease}
        if transaction_id is not None:
            payload["transaction_id"] = transaction_id
        return self._call("POST", f"/v1/sessions/{session_id}/transactions", payload)

    def report_state(self, session_id, resident_bytes, *, node_id=None, lease=None):
        payload = {"resident_bytes": resident_bytes}
        if node_id is not None:
            payload["node_id"] = node_id
        if lease is not None:
            payload["lease"] = lease
        return self._call("POST", f"/v1/sessions/{session_id}/state", payload)

    def create_snapshot(
        self,
        session_id,
        *,
        snapshot_id,
        size,
        content_hash,
        lease,
        version=None,
        tier="cold",
        ttl=None,
    ):
        payload = {
            "snapshot_id": snapshot_id,
            "bytes": size,
            "content_hash": content_hash,
            "tier": tier,
            "lease": lease,
        }
        if version is not None:
            payload["version"] = version
        if ttl is not None:
            payload["ttl"] = ttl
        return self._call("POST", f"/v1/sessions/{session_id}/snapshots", payload)

    def get_snapshot(self, session_id, snapshot_id):
        return self._call(
            "GET", f"/v1/sessions/{session_id}/snapshots/{snapshot_id}"
        )
