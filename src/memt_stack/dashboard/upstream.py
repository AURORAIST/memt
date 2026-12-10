"""上游 MemT/SGLang 只读接口采集。"""

import http.client
import json
from urllib.parse import urlparse


class Upstream:
    def __init__(self, base_url):
        parsed = urlparse(base_url)
        self.scheme = parsed.scheme or "http"
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_url = base_url.rstrip("/")

    def _conn(self, timeout):
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def get_json(self, path, timeout=3.0):
        conn = self._conn(timeout)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            body = response.read()
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status}")
            return json.loads(body.decode("utf-8", "replace"))
        finally:
            conn.close()

    def get_text(self, path, timeout=3.0):
        conn = self._conn(timeout)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            body = response.read()
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status}")
            return body.decode("utf-8", "replace")
        finally:
            conn.close()
