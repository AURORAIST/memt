# 在会话被驱逐时持久化已确认的 token 前缀，供重新创建后的增量续传校验。

"""Durable acknowledged token prefixes for delta-append continuation.

The service mirrors the conversation in memory, but an eviction removes that
mirror. Without a durable copy, the next create can only accept a full history
replay. A small JSON sidecar per session keeps the prefix available across
eviction and restart; it is written only when a session is evicted, never on the
turn path.

The sidecar is deliberately *not* a snapshot: it carries token ids only, lives
under ``continuation/`` and never ends in ``.safetensors``, so snapshot listing,
restore and pruning cannot see or confuse it.
"""

import json
import os
from pathlib import Path

from memt_stack.inference.protocol import PrefixDigest
from memt_stack.inference.runtime.config import MAX_SNAPSHOT_NAME_LENGTH

FORMAT = "memt-continuation-v1"
# A prefix longer than this cannot belong to any supported model context and
# would only allow a malformed request to allocate an unbounded list on load.
MAX_CONTEXT_TOKENS = 1 << 20


def _path(directory, session):
    if not directory or not isinstance(session, str):
        return None
    if not session or len(session) > MAX_SNAPSHOT_NAME_LENGTH:
        return None
    if any(
        character not in "._-" and not character.isalnum() for character in session
    ):
        return None
    return Path(directory).resolve() / "continuation" / f"{session}.json"


def save(directory, session, tokens):
    """Atomically persist ``tokens`` as the acknowledged prefix of ``session``."""
    path = _path(directory, session)
    if path is None or not tokens:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "prefix_hash": PrefixDigest(tokens).hexdigest(),
        "tokens": list(tokens),
    }
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        return True
    except OSError:
        temporary.unlink(missing_ok=True)
        return False


def load(directory, session):
    """Return the stored prefix, or ``None`` when absent/corrupt/mismatched."""
    path = _path(directory, session)
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        return None
    tokens = payload.get("tokens")
    if (
        not isinstance(tokens, list)
        or not tokens
        or len(tokens) > MAX_CONTEXT_TOKENS
        or any(type(token) is not int or token < 0 for token in tokens)
    ):
        return None
    # A truncated or hand-edited file must not silently authorize a different
    # continuation, so the stored digest is re-derived rather than trusted.
    if PrefixDigest(tokens).hexdigest() != payload.get("prefix_hash"):
        return None
    return tokens


def remove(directory, session):
    path = _path(directory, session)
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
