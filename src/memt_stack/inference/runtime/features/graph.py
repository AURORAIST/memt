# 图配置、重叠调度与查询分块的解析和校验，并生成执行身份。

"""Graph, overlap and query-chunk validation."""

import os
from dataclasses import replace
from importlib import import_module

from memt_stack.inference.runtime.features.flags import (
    commit_chunk_policy,
    enabled,
    native_flag,
    overlap_phases,
)


def validate_flash_decode_graph(args):
    """Replay correctness only. Numerics tier is validated separately."""
    if not enabled("MEMORY_DECODE_GRAPH"):
        return
    # Names are listed so a typo produces an error naming the variable: enabled()
    # treats an absent switch as its default, so a misspelt one is otherwise
    # indistinguishable from one the operator never set.
    required = (
        ("MEMT_EXPERIMENT_PADDED_DECODE_QUERY", "1"),
        # The supplied overlay retains captured tensors independently of the
        # optional deterministic arithmetic profile.
        ("SGLANG_DSV4_PIN_DECODE_INTERMEDIATES", "1"),
    )
    missing = [
        name
        for name, want in required
        if not (
            native_flag(name)
            if name.startswith("SGLANG_")
            else os.environ.get(name) == want
        )
    ]
    if missing or getattr(args, "speculative_skip_dp_mlp_sync", False):
        raise ValueError(
            "Flash memory decode graph requires enabled replay safety features; "
            "missing or wrong: %s%s"
            % (
                ", ".join(missing) or "(none)",
                "; and --speculative-skip-dp-mlp-sync must be off"
                if getattr(args, "speculative_skip_dp_mlp_sync", False)
                else "",
            )
        )


def require_flash_capture_owners():
    """Check the native lifetime API independently of top-k selection policy."""
    native = import_module("sglang.srt.models.deepseek_v4")
    if getattr(native, "DSV4_DECODE_OWNERS_API_VERSION", None) != 1:
        raise ValueError("Flash graph requires captured tensor ownership API v1")


def validate_native_kv_capacity(actual, requested):
    if (
        enabled("REQUIRE_NATIVE_KV_CAPACITY")
        and requested is not None
        and actual < requested
    ):
        raise MemoryError(
            f"Native KV capacity was clipped from requested={requested} to actual={actual}; "
            "increase --mem-fraction-static or reduce MemT state reservations. "
            "This strict experiment requires the requested capacity before readiness."
        )


def sync_graph_config(args):
    """Use resolved native backends for worker hooks; reject unsupported ones."""
    graph = args.cuda_graph_config
    phases = {phase: getattr(graph, phase) for phase in ("prefill", "decode")}
    for phase, config in phases.items():
        if config.backend not in ("disabled", "breakable"):
            raise ValueError(
                f"MemT {phase} graph requires disabled or breakable backend"
            )
    args.cuda_graph_config = replace(graph, **phases)
    os.environ.update(
        {
            "MEMT_EXPERIMENT_" + phase.upper() + "_GRAPH": "1"
            if config.backend == "breakable"
            else "0"
            for phase, config in phases.items()
        }
    )
    if enabled("MEMORY_DECODE_GRAPH"):
        if phases["decode"].backend != "breakable" or not enabled("SLOT_READ"):
            raise ValueError(
                "Memory decode graph requires breakable decode and SLOT_READ=1"
            )
        if any(overlap_phases()):
            raise ValueError("Memory decode graph requires overlap scheduling disabled")
        if getattr(args, "enable_pdmux", False):
            raise ValueError(
                "Memory decode graph does not support concurrent PDMux streams"
            )


def validate_overlap(args):
    requested = any(overlap_phases())
    if bool(getattr(args, "disable_overlap_schedule", False)) == requested:
        raise ValueError("Resolved native overlap does not match MemT experiment flags")


def validate_graphs(args):
    graph = args.cuda_graph_config
    for phase in ("prefill", "decode"):
        item = (
            graph.get(phase, {}) if isinstance(graph, dict) else getattr(graph, phase)
        )
        backend = item.get("backend") if isinstance(item, dict) else item.backend
        if backend != "disabled" and not (
            backend == "breakable" and enabled(phase.upper() + "_GRAPH")
        ):
            raise ValueError(
                f"MemT {phase} graph requires explicit breakable experiment"
            )


def validate_query_chunks(args):
    """Query budgets follow native page geometry, not memory write-event size."""
    chunk = getattr(args, "chunked_prefill_size", None)
    if type(chunk) is int and chunk == -1:
        return
    if type(chunk) is not int or chunk <= 0 or not enabled("QUERY_CHUNKS"):
        raise ValueError("Query chunking requires QUERY_CHUNKS=1 and a positive budget")
    page = getattr(args, "page_size", None)
    # server_args.py:7639-7645 asserts chunked_prefill_size % page_size == 0, and
    # DP attention divides the operator's value by dp_size first
    # (server_args.py:5616-5620), so an 8192 budget on dp 3 arrives as 2730.
    # Checking only `chunk >= page` let that through to a bare native assert.
    if page is not None and chunk % page:
        raise ValueError(
            f"Query chunk budget {chunk} must be a multiple of native page size "
            f"{page}; note that DP attention divides the configured budget by "
            "dp_size before this check"
        )


def execution_identity(args):
    """Report resolved native settings, including the post-DP chunk budget."""
    graph = args.cuda_graph_config
    backends = {}
    for phase in ("prefill", "decode"):
        item = graph[phase] if isinstance(graph, dict) else getattr(graph, phase)
        backends[phase] = item["backend"] if isinstance(item, dict) else item.backend
    prefill, decode = overlap_phases()
    from dataclasses import asdict

    from memt_stack.inference.runtime.execution.query_coalescing import config_from_env

    coalescing = config_from_env()
    result = dict(
        graph_backends=backends,
        # A memory decode graph is not a single switch: it implies a reader, a
        # query geometry, a selection policy and captured-tensor ownership.
        # Recording them here keeps the run identity self-describing, so an arm
        # cannot be described as "graph on" while its selection policy differs
        # from the model the numbers were attributed to.
        memory_decode_graph=dict(
            enabled=enabled("MEMORY_DECODE_GRAPH"),
            slot_read=enabled("SLOT_READ"),
            padded_decode_query=enabled("PADDED_DECODE_QUERY"),
            c4_stable_topk=enabled("C4_STABLE_TOPK"),
            pin_decode_intermediates=native_flag(
                "SGLANG_DSV4_PIN_DECODE_INTERMEDIATES"
            ),
        ),
        metadata_cache=enabled("METADATA_CACHE"),
        native_radix_cache=enabled("NATIVE_RADIX_CACHE"),
        slot_read=enabled("SLOT_READ"),
        nano_compile=enabled("NANO_COMPILE"),
        fused_wy_u=enabled("FUSED_WY_U"),
        commit_plan_cache=enabled("COMMIT_PLAN_CACHE"),
        padded_decode_query=enabled("PADDED_DECODE_QUERY"),
        require_native_kv_capacity=enabled("REQUIRE_NATIVE_KV_CAPACITY"),
        commit_chunk_policy=commit_chunk_policy(),
        commit_semantics_version="atomic-fresh-kv-v1",
        prefill_overlap=prefill,
        decode_overlap=decode,
        query_coalescing=asdict(coalescing) if coalescing else None,
        disable_overlap_schedule=args.disable_overlap_schedule,
        query_chunk_per_rank=args.chunked_prefill_size,
    )
    return result
