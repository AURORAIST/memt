"""调用方身份与静态 API key 鉴权。"""

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    id: str
    role: str = "user"


class ApiKeyAuth:
    """静态 API key -> Principal 映射；P0 的参考鉴权实现。"""

    def __init__(self, keys):
        self._keys = dict(keys)

    def principal(self, key):
        if not key:
            return None
        entry = self._keys.get(key)
        if entry is None:
            return None
        if isinstance(entry, Principal):
            return entry
        return Principal(str(entry["id"]), entry.get("role", "user"))


def load_api_keys(raw=None):
    """解析 JSON：{"token": {"id": "...", "role": "admin|user|agent"}}。"""
    raw = os.environ.get("MEMT_STATE_API_KEYS", "") if raw is None else raw
    if not raw or not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("MEMT_STATE_API_KEYS must be a JSON object")
    keys = {}
    for token, value in data.items():
        if isinstance(value, str):
            keys[token] = Principal(value, "user")
        elif isinstance(value, dict) and "id" in value:
            keys[token] = Principal(str(value["id"]), value.get("role", "user"))
        else:
            raise ValueError("each API key needs an id")
    return keys
