"""Pinned SGLang streaming-session ownership, used only on scheduler control.

The MemT memory slot and native KV slot have the same safe session ID. This
module does not enable radix sharing between different memory states.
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


def open_kv(scheduler: Scheduler, session: str) -> None:
    from sglang.srt.managers.io_struct import OpenSessionReqInput

    _cache(scheduler)
    result = scheduler.session_controller.open(
        OpenSessionReqInput(
            session_id=session, capacity_of_str_len=0, streaming=True, timeout=None
        )
    )
    if not result.success:
        raise SessionError("Native KV session already exists")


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


def close_kv(scheduler: Scheduler, session: str) -> bool:
    """Request native-only close and acknowledge once its cache slot is gone."""
    from sglang.srt.managers.io_struct import CloseSessionReqInput

    cache = _cache(scheduler)
    controller = scheduler.session_controller
    native = controller.get(session)
    if native is not None and not (native.close_on_finish and native._inflight):
        controller.close(CloseSessionReqInput(session_id=session))
    return session not in controller and session not in cache.slots


def reset_kv(scheduler: Scheduler, session: str) -> None:
    """Clear retained KV/Mamba while keeping the MemT session and transaction."""
    native = scheduler.session_controller.get(session)
    if native is not None and native._inflight:
        raise SessionError("Wait for native request retirement before KV reset")
    if not close_kv(scheduler, session):
        raise SessionError("Native KV close has not completed")
    # If open failed after an earlier close, the next attempt can reopen.
    open_kv(scheduler, session)
