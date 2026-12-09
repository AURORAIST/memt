"""Configuration inheritance and typed CLI overrides, independent of execution."""
import json
from copy import deepcopy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT = REPO_ROOT / "memt"
WORKSPACE = REPO_ROOT.parent


def merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def load_config(path, overrides=(), _parents=()):
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError("Configuration inheritance cycle")
    current = json.loads(path.read_text())
    parent = current.pop("extends", None)
    config = merge(load_config(path.parent / parent, _parents=(*_parents, path)), current) if parent else current
    for assignment in overrides:
        key, separator, raw = assignment.partition("=")
        if not separator or not key:
            raise ValueError("Use --set section.parameter=value")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"Unknown configuration section: {key}")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"Unknown configuration parameter: {key}")
        target[parts[-1]] = value
    def expand(value):
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        if not isinstance(value, str):
            return value
        return (
            value.replace("{workspace}", str(WORKSPACE))
            .replace("{project}", str(PROJECT))
            .replace("{repo}", str(REPO_ROOT))
        )
    return expand(config)
