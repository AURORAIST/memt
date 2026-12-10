"""控制面 HTTP/JSON 客户端（仅标准库）。"""

import json
import urllib.error
import urllib.request

from .errors import AgentError


class ControlPlaneClient:
    """控制面 HTTP/JSON 客户端（仅标准库）。"""

    def __init__(self, base_url, api_key, *, timeout=10.0, transport=None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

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
            raise AgentError(f"{method} {path} failed: {error.code} {body}") from error
        except (OSError, ValueError) as error:
            raise AgentError(f"{method} {path} failed: {error}") from error

    def create_session(self, user_id, model_identity, *, session_id=None, node_id=None):
        payload = {"model_identity": model_identity}
        if session_id is not None:
            payload["session_id"] = session_id
        if node_id is not None:
            payload["node_id"] = node_id
        return self._call("POST", f"/v1/users/{user_id}/sessions", payload)

    def lease(self, session_id, action, *, ttl=30.0, token=None, holder=None):
        payload = {"action": action, "ttl": ttl}
        if token is not None:
            payload["token"] = token
        if holder is not None:
            payload["holder"] = holder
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
