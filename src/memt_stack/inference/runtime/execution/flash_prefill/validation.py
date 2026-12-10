# 捕获请求校验：执行固定版本的原生规则，仅放宽两条明确审计过的配置规则。

"""Audited native validation for bounded Flash capture attempts."""

import ast
import hashlib
import inspect
import textwrap
from copy import copy

from memt_stack.inference.runtime.execution.flash_prefill.intent import prefill_identity

# Only these two audited *configuration* rules are relaxed for an explicit
# experimental request. Every other predicate is executed from native source.
# Never install this modified function on ServerArgs or modify its source file.
_RULE_SOURCE_SHA = "9d5197c492584639519573c9e45f0e23c1147ccb89e2d2abcd2c404e4e875046"
_EXPERIMENT_RULES = {
    "DeepSeek-V4 (heavy capture-pool memory pressure)",
    "DP attention",
}
_DSV4_SOURCE_SHA = "57e6a41f005e4f28a12394addb028cb4777b0f05026a8cbcefc0319527f74ea7"


def audited_native_validator(source, namespace):
    """Extract pinned native predicates, omitting only the two named rules."""
    # Hash the reviewed method text, not Python-version-dependent AST dumps.
    # Full-file ASTs also retain class indentation INSIDE multiline strings,
    # unlike parsing dedented inspect.getsource(). Keep both paths identical.
    canonical = textwrap.dedent(source).strip() + "\n"
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    if digest != _RULE_SOURCE_SHA:
        raise ValueError(
            f"Flash native rule source changed; review required (sha256={digest})"
        )
    tree = ast.parse(canonical)
    node = tree.body[0]
    rule_list = next(
        n.value
        for n in node.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "rules" for t in n.targets)
    )
    kept = [
        rule for rule in rule_list.elts if rule.elts[0].value not in _EXPERIMENT_RULES
    ]
    rule_list.elts = kept
    scope = dict(namespace)
    exec(
        compile(
            ast.fix_missing_locations(tree), "<audited-native-flash-rules>", "exec"
        ),
        scope,
    )
    return scope[node.name]


def _check_capture_scope(args, intent):
    resolved = args._resolved()
    config = args.get_model_config()
    required = {
        "device": "cuda",
        "pp_size": 1,
        "dcp_size": 1,
        "disable_overlap_schedule": True,
        "enable_two_batch_overlap": False,
        "enable_memory_saver": False,
        "disaggregation_mode": "null",
        "enable_torch_compile": False,
        "enable_hierarchical_cache": False,
        "cpu_offload_gb": 0,
        "enable_symm_mem": False,
        "enable_dsa_prefill_context_parallel": False,
        "enable_prefill_cp": False,
        "enable_deepseek_v4_fp4_indexer": False,
        "enable_eplb": False,
        "debug_cuda_graph": False,
    }
    mismatches = [
        key for key, value in required.items() if getattr(args, key, None) != value
    ]
    # Replay consensus gathers one vote per DP rank on the world CPU group, then
    # requires len(votes) == dp_size. That only lines up when every rank owns one
    # attention replica, so the layout needs attention TP1 (tp == dp) and the
    # MoE split that was validated (ep == tp). Any DP >= 2 qualifies; the
    # 4-rank layout is the tested one, not a support boundary.
    tp_size = getattr(args, "tp_size", None)
    dp_size = getattr(args, "dp_size", None)
    ep_size = getattr(args, "ep_size", None)
    layout_ok = (
        type(tp_size) is int
        and type(dp_size) is int
        and type(ep_size) is int
        and dp_size >= 2
        and tp_size == dp_size
        and ep_size == tp_size
    )
    if (
        mismatches
        or not layout_ok
        or config.hf_config.model_type != "memt_deepseek_v4"
        or config.is_multimodal
        or not resolved.enable_dp_attention
        or resolved.attn_cp_size != 1
        or resolved.moe_a2a_backend != "none"
        or resolved.quantization is not None
        or args.speculative_algorithm is not None
        or args.expert_distribution_recorder_mode is not None
        or args.load_format not in ("auto", "safetensors")
    ):
        detail = mismatches + (
            [] if layout_ok else [f"layout tp={tp_size} dp={dp_size} ep={ep_size}"]
        )
        raise ValueError(
            "Outside Flash capture scope (needs attention TP1: tp == dp == ep, DP >= 2): "
            + ", ".join(detail)
        )


def validate_capture_request(args, intent, *, native_validator=None):
    """Permit a bounded capture ATTEMPT, never restore a disabled backend.

    Invoke after prepare_server_args and again in each worker before capture.
    The native validator operates on a private config copy. OOM, capture errors
    and numerical qualification remain real experiments, not static promises.
    """
    _check_capture_scope(args, intent)
    phase = args.cuda_graph_config.prefill
    locks = getattr(args, "_cuda_graph_config_locked", set())
    if (
        phase.backend != "breakable"
        or tuple(phase.bs or ()) != intent.capture_tokens
        or phase.max_bs != max(intent.capture_tokens)
        or not {("prefill", k) for k in ("backend", "bs", "max_bs")} <= locks
    ):
        raise ValueError("Flash requested/resolved capture config or locks differ")
    if native_validator is None:
        method = type(args)._disable_breakable_cudagraph_if_incompatible
        native_validator = audited_native_validator(
            inspect.getsource(method), method.__globals__
        )
    private = copy(args)
    private.cuda_graph_config = copy(args.cuda_graph_config)
    private.cuda_graph_config.prefill = copy(phase)
    native_validator(private)
    if private.cuda_graph_config.prefill.backend != "breakable":
        raise ValueError("Remaining native prefill compatibility veto")
    return {
        **prefill_identity(intent, phase),
        "status": "capture_attempt_permitted",
        "relaxed_native_rules": sorted(_EXPERIMENT_RULES),
        "native_rule_source_sha256": _RULE_SOURCE_SHA,
        "replay_scope": "all DP4 ranks active, equal exact "
        + "/".join(map(str, intent.capture_tokens))
        + " tokens",
    }
