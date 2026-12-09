"""Worker-issued prefix namespaces tied to immutable published content."""

import hashlib
import json


def validate_configuration(args, model, runtime):
    """A resident path: native cache owns both attention KV and GDN checkpoints."""
    if model != "memt-qwen35-adapted":
        raise ValueError(
            "Memory prefix reuse currently supports the Qwen3.5 adaptation"
        )
    if args.disable_radix_cache:
        raise ValueError("Memory prefix reuse conflicts with disable_radix_cache")
    if getattr(args, "radix_cache_backend", None) is not None:
        raise ValueError(
            "Memory prefix reuse currently requires the native built-in backend"
        )
    if (
        not args.disable_overlap_schedule
        or args.chunked_prefill_size != -1
        or any(
            getattr(args, name, 1) != 1 for name in ("tp_size", "dp_size", "ep_size")
        )
    ):
        raise ValueError(
            "Memory prefix reuse requires single-rank serialized full prefill"
        )
    if (
        getattr(args, "enable_hierarchical_cache", False)
        or getattr(args, "enable_streaming_session", False)
        or runtime.get("host_state_capacity", 0)
        or runtime.get("matrix_hbm_bytes", 0)
    ):
        raise ValueError(
            "This prefix path requires resident state without hierarchical or streaming caches"
        )
    if (
        args.page_size != 1
        or getattr(args, "mamba_radix_cache_strategy", None) != "extra_buffer"
        or type(args.max_mamba_cache_size) is not int
        or args.max_mamba_cache_size < 1
    ):
        raise ValueError(
            "Memory prefix reuse requires page size 1, chunk-aligned extra_buffer checkpoints and bounded max_mamba_cache_size"
        )
    from sglang.srt.server_args import FLA_CHUNK_SIZE

    chunk = args.mamba_cache_chunk_size
    context = args.context_length
    interval = args.mamba_track_interval
    if (
        type(chunk) is not int
        or chunk < 1
        or chunk % FLA_CHUNK_SIZE
        or type(context) is not int
        or context < 1
        or type(interval) is not int
        or interval <= context
        or interval % chunk
    ):
        raise ValueError(
            "Memory prefix reuse requires an explicit context bound and a chunk-aligned "
            "mamba_track_interval above that bound; decode-generated checkpoints are not admitted"
        )
    for phase in ("prefill", "decode"):
        backend = getattr(args, "linear_attn_" + phase + "_backend", None) or getattr(
            args, "linear_attn_backend", None
        )
        if backend != "triton":
            raise ValueError(
                "Memory prefix reuse currently requires Triton GDN kernels"
            )


def cache_identity(sessions, rid):
    prepared = sessions.requests[rid]
    if prepared.request.operation != "query":
        return None
    state = sessions.states.resolve(prepared.state_handle)
    read = sessions.memory_read[prepared.request.session]
    # With memory injection disabled, the native forward has no dependency on
    # MemT content. Keep owner/epoch isolation while allowing those prefixes
    # to survive writes that cannot affect their values.
    origin = (
        state.content_origin or (state.handle.state_id, state.content_version)
        if read
        else (0, 0)
    )
    return {
        "origin": list(origin),
        "memory_read": read,
    }


def cache_namespace(epoch, rank, identity, *, write_nonce=None, owner=None):
    if write_nonce is not None:
        return "memt-write:" + epoch + ":" + write_nonce
    if (
        not isinstance(identity, dict)
        or set(identity) != {"origin", "memory_read"}
        or type(identity["memory_read"]) is not bool
        or not isinstance(identity["origin"], (tuple, list))
        or len(identity["origin"]) != 2
        or any(type(n) is not int or n < 0 for n in identity["origin"])
    ):
        raise ValueError("Invalid worker prefix-cache identity")
    content = [epoch, rank, identity]
    if owner is not None:
        if not isinstance(owner, str) or not owner:
            raise ValueError("Invalid authenticated cache owner")
        content.append(owner)
    payload = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return "memt-query:" + hashlib.sha256(payload.encode()).hexdigest()
