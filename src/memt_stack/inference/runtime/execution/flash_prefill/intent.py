# Flash 预填充意图与显式配置：在原生参数解析前固化请求并给出 JSON 配置。

"""Trusted Flash-prefill intent and explicit capture configuration."""

from dataclasses import dataclass

CAPTURE_TOKEN_GEARS = (512, 1024, 4096)


def _counts(values):
    if not isinstance(values, (list, tuple)):
        return ()
    if any(type(n) is not int or n < 0 for n in values):
        return ()
    return tuple(values)


def _buckets(values):
    result = _counts(values)
    valid = result and result[0] > 0 and tuple(sorted(set(result))) == result
    return result if valid else ()


@dataclass(frozen=True)
class FlashPrefillIntent:
    """Trusted MemT-Flash request, saved before native config can disable it."""

    requested_backend: str
    capture_tokens: tuple[int, ...]
    dp_size: int

    def __post_init__(self):
        if self.requested_backend not in ("disabled", "breakable"):
            raise ValueError("Flash prefill requires disabled or breakable")
        if type(self.dp_size) is not int or self.dp_size < 1:
            raise ValueError("dp_size must be a positive integer")
        if type(self.capture_tokens) is not tuple or (
            self.requested_backend == "breakable" and not _buckets(self.capture_tokens)
        ):
            raise ValueError("Explicit sorted positive capture tokens are required")


def prefill_identity(intent, resolved_prefill):
    """Report native resolution honestly; never re-enable or claim GPU success."""
    resolved_tokens = tuple(resolved_prefill.bs or ())
    resolved_backend = resolved_prefill.backend
    requested = intent.requested_backend == "breakable"
    if not requested:
        status = "not_requested"
    elif resolved_backend == "disabled":
        status = "disabled_by_native"
    else:
        status = "resolved_unqualified"
    pending = (
        (
            "capture_pool_bound",
            "c4_scratch_lifetime",
            "dp_collective_padding",
            "cuda_metadata_state_validation",
        )
        if requested
        else ()
    )
    if requested and resolved_tokens != intent.capture_tokens:
        pending += ("resolved_shapes_changed",)
    return {
        "model": "memt-flash",
        "requested_backend": intent.requested_backend,
        "resolved_backend": resolved_backend,
        "requested_capture_tokens": list(intent.capture_tokens),
        "resolved_capture_tokens": list(resolved_tokens),
        "dp_size": intent.dp_size,
        "status": status,
        "gpu_qualified": False,
        "pending": list(pending),
    }


def explicit_capture_config(intent):
    """Native JSON phase config: locks backend, bs AND max_bs before parsing.

    Explicit backend already skips native's blanket cascade (server_args:3656).
    validate_capture_request MUST run after resolution and before construction.
    Topology is deliberately NOT checked here: this runs before SGLang parses
    --tp/--dp/--ep, so the real sizes are not known yet. See _check_capture_scope.
    """
    if (
        intent.requested_backend != "breakable"
        or not intent.capture_tokens
        or not set(intent.capture_tokens) <= set(CAPTURE_TOKEN_GEARS)
    ):
        raise ValueError("Flash capture scope is explicit DP4, 512/1024/4096 only")
    return {
        "backend": "breakable",
        "bs": list(intent.capture_tokens),
        "max_bs": max(intent.capture_tokens),
    }
