# 回放共识：每个 DP rank 产生本地投票，再聚合并限制批次。

"""Per-rank replay votes and cluster agreement."""

from copy import copy
from dataclasses import dataclass

from memt_stack.inference.runtime.execution.decode_graph import query_graph_allowed
from memt_stack.inference.runtime.execution.flash_prefill.intent import _buckets, _counts


@dataclass(frozen=True)
class ReplayVote:
    rank: int
    dp_size: int
    capture_tokens: tuple[int, ...]
    original_counts: tuple[int, ...]
    bucket: int | None
    reasons: tuple[str, ...]

    @property
    def eligible(self):
        """Necessary local conditions only; not a capture/enablement receipt."""
        return not self.reasons


@dataclass(frozen=True)
class ReplayAgreement:
    allowed: bool
    bucket: int | None
    reasons: tuple[str, ...]


def _replay_gear(max_tokens, gears):
    """Smallest captured gear for the global maximum, or None if R2 rejects it.

    Mirrors native can_run_graph: above the largest gear, or padded beyond the
    2x factor, falls back to eager. Every rank evaluates the same all-gathered
    maximum, so the answer is identical cluster-wide.
    """
    if max_tokens <= 0:
        return None
    gear = next((size for size in gears if size >= max_tokens), None)
    if gear is None or gear > max_tokens * _PADDING_FACTOR:
        return None
    return gear


# Native _MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR; re-checked here only to keep
# eager fallback on native eager shapes before MAX_LEN normalization.
_PADDING_FACTOR = 2


def _protocol_reasons(runner, batch):
    backend = runner.model_runner.attn_backend
    runtime = getattr(runner.model_runner.model, "memt_runtime", None)
    hooks = (
        "init_forward_metadata_for_breakable_cuda_graph_capture",
        "prepare_forward_metadata_for_breakable_cuda_graph_replay",
    )
    if runtime is None:
        return ("memt_query_veto",)
    # MAX_LEN normalization rewrites idle and decode ranks into EXTEND and keeps
    # the real mode in _original_forward_mode; judge the real mode. A rank
    # decoding while another rank prefills is the mixed-phase case.
    original_mode = getattr(batch, "_original_forward_mode", None) or batch.forward_mode
    if original_mode.is_decode():
        return ("dp_phase_mixed",)
    if not query_graph_allowed(runtime, batch, "prefill"):
        return ("memt_query_veto",)
    if not (original_mode.is_extend() or original_mode.is_idle()):
        return ("original_mode_not_extend",)
    if (
        runner.prefill_backend_name != "breakable"
        or not runner.use_captured_attn_metadata
        or not getattr(
            backend, "use_captured_forward_metadata_for_breakable_cuda_graph", False
        )
        or not all(callable(getattr(backend, name, None)) for name in hooks)
    ):
        return ("captured_metadata_protocol_missing",)
    return ()


def _batch_reasons(batch, counts, rank, dp_size):
    """Check that this rank holds native's MAX_LEN layout for the shared maximum.

    Every rank must be padded to the same maximum; its own live spans may be
    shorter, and an idle rank must be native's single dummy request.
    """
    if len(counts) != dp_size:
        return ("original_dp_counts_missing",)
    max_tokens = max(counts)
    if max_tokens == 0:
        return ("original_dp_idle",)
    effective = _counts(getattr(batch, "global_num_tokens_cpu", None))
    if effective != (max_tokens,) * dp_size or len(batch.input_ids) != max_tokens:
        return ("dp_token_counts_inconsistent",)
    padding_mode = getattr(batch, "dp_padding_mode", None)
    if padding_mode is None or not padding_mode.is_max_len():
        return ("dp_max_len_required",)
    if getattr(batch, "global_dp_buffer_len", None) != max_tokens * dp_size:
        return ("dp_collective_buffer_mismatch",)
    if not getattr(batch, "can_run_dp_breakable_cuda_graph", False):
        return ("native_dp_veto",)
    lengths = _counts(getattr(batch, "extend_seq_lens_cpu", None))
    prefixes = _counts(getattr(batch, "extend_prefix_lens_cpu", None))
    bs = batch.batch_size
    original_mode = getattr(batch, "_original_forward_mode", None)
    was_idle = original_mode is not None and original_mode.is_idle()
    if counts[rank] == 0:
        # Native fabricates one request covering the padded rows.
        if (
            not was_idle
            or batch.rids
            or bs != 1
            or lengths != (max_tokens,)
            or prefixes != (0,)
        ):
            return ("idle_rank_dummy_inconsistent",)
        return ()
    if was_idle:
        # A rank with real tokens cannot have been idle before normalization.
        return ("idle_rank_dummy_inconsistent",)
    if (
        len(lengths) != bs
        or len(prefixes) != bs
        or len(batch.rids or []) != bs
        or not all(lengths)
        or sum(lengths) != counts[rank]
        or getattr(batch, "num_token_non_padded_cpu", None) != counts[rank]
    ):
        return ("request_token_spans_inconsistent",)
    return ()


def _fallback_class(batch, counts, gears):
    """Fallback cause for rounds _preserve_eager_padding already sent to eager.

    Those rounds stay in native SUM_LEN layout, so the layout checks below
    would only report the mechanism (dp_max_len_required), not the cause.
    """
    if getattr(batch, "_memt_dp_phase_mixed", False):
        return ("dp_phase_mixed",)
    if not getattr(batch, "_memt_graph_allowed", True):
        return ("memt_query_veto",)
    if not counts or not gears:
        return ()
    max_tokens = max(counts)
    if max_tokens > max(gears):
        return ("over_max_gear",)
    if max_tokens > 0 and _replay_gear(max_tokens, gears) is None:
        return ("below_padding_factor",)
    return ()


def replay_vote(runner, batch, *, rank, native_can_run):
    """Evaluate host metadata and retain the original eligibility delegate.

    Call on every rank before execution-path divergence. No tensor reads,
    collectives, metadata rewriting, capture or file writes occur here.
    native_can_run is the unbound original (runner, batch) callable; it must
    not point back to this adapter. Native exceptions propagate unchanged.
    """
    dp_size = runner.dp_size
    tokens = _buckets(runner.capture_num_tokens)
    original = _counts(getattr(batch, "original_global_num_tokens_cpu", None))
    bucket = next((s for s in tokens if s >= len(batch.input_ids)), None)
    reasons = _protocol_reasons(runner, batch)
    if not tokens:
        reasons += ("capture_shape_unavailable",)
    elif bucket is None:
        reasons += ("over_max_gear",)  # above the largest gear
    if not reasons:
        reasons = _fallback_class(batch, original, tokens) or _batch_reasons(
            batch, original, rank, dp_size
        )
    if not reasons and not native_can_run(runner, batch):
        reasons = ("native_veto",)
    return ReplayVote(rank, dp_size, tokens, original, bucket, reasons)


def agree_replay(votes, *, dp_size):
    """Validate votes all-gathered by the caller; never infer absent ranks."""
    votes = tuple(votes)
    if (
        len(votes) != dp_size
        or any(not isinstance(v, ReplayVote) for v in votes)
        or {v.rank for v in votes} != set(range(dp_size))
        or any(v.dp_size != dp_size for v in votes)
    ):
        return ReplayAgreement(False, None, ("rank_votes_incomplete",))
    signatures = {(v.capture_tokens, v.original_counts, v.bucket) for v in votes}
    reasons = tuple(sorted({reason for v in votes for reason in v.reasons}))
    if len(signatures) != 1:
        reasons += ("rank_shape_disagreement",)
    if any(v.bucket is None for v in votes):
        reasons += ("capture_shape_unavailable",)
    return ReplayAgreement(
        not reasons, votes[0].bucket if not reasons else None, reasons
    )


def restrict_batch(batch, agreement):
    """Return a shallow view with an additional veto; preserve caller metadata."""
    view = copy(batch)
    view._memt_graph_allowed = bool(
        getattr(batch, "_memt_graph_allowed", True) and agreement.allowed
    )
    return view
