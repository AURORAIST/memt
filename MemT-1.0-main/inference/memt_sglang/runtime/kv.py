"""Native SGLang session-state operations used on scheduler control.

MemT Memory Session ownership is delegated to the native SessionController
lifecycle observer. This module only inspects or resets SGLang-owned state.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from memt_sglang.protocol import SessionError

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.session.streaming_session import StreamingSession


def require_lifecycle_api() -> None:
    module = import_module("sglang.srt.session.streaming_session")
    if getattr(module, "MEMT_LIFECYCLE_API_VERSION", None) != 1:
        raise SessionError(
            "MemT retained KV requires SGLang lifecycle patch API v1. "
            "Apply the lifecycle patch with tools/apply_sglang_patch.py and run "
            "with the patched SGLang checkout."
        )


def _cache(scheduler: Scheduler) -> StreamingSession:
    from sglang.srt.session.streaming_session import StreamingSession

    require_lifecycle_api()
    cache = scheduler.tree_cache
    if isinstance(cache, StreamingSession):
        return cache
    embedded = getattr(cache, "session", None)
    if isinstance(embedded, StreamingSession):
        return embedded
    raise SessionError("KV retention requires --enable-streaming-session")


def kv_status(scheduler: Scheduler, session: str):
    native = scheduler.session_controller.get(session)
    if native is None:
        raise SessionError("Native KV session expired")
    slot = _cache(scheduler).slots.get(session)
    return {
        "mode": "native_streaming_session",
        "inflight": native._inflight,
        "resident": slot is not None and slot.kv is not None,
        "cached_tokens": slot.kv_committed_len if slot is not None else 0,
        # Observations, not a promise that all SWA historical rows exist.
        "req_pool_idx": slot.req_pool_idx if slot is not None else None,
        "mamba_state_present": slot is not None and slot.mamba_pool_idx is not None,
    }


def reset_kv(scheduler: Scheduler, session: str) -> None:
    """Clear native KV/Mamba continuation without closing the logical session."""
    native = scheduler.session_controller.get(session)
    if native is None:
        raise SessionError("Native SGLang session does not exist")
    scheduler.session_controller.reset_state(session)
