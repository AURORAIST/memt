# 回放侧钩子：归一化后的全 rank 投票、桶布局改写与执行证据计数。

"""Replay-side worker hooks."""

from functools import wraps

from memt_stack.inference.runtime.execution import graph_stats
from memt_stack.inference.runtime.execution.flash_prefill.capture import _is_flash
from memt_stack.inference.runtime.execution.flash_prefill.capture_hooks import (
    preserve_eager_padding,
)
from memt_stack.inference.runtime.execution.flash_prefill.replay import (
    ReplayVote,
    agree_replay,
    replay_vote,
)


def install_replay_consensus(
    intent, runner_cls, model_runner_cls, gather, rank, emit, replay_observer=None
):
    prepare = model_runner_cls._prepare_eager_forward_batch
    native_can_run = runner_cls.can_run_graph

    @wraps(prepare)
    def normalized(self, batch):
        preserve_eager_padding(self, batch, intent)
        result = prepare(self, batch)
        if not _is_flash(self):
            return result
        runner = self.prefill_cuda_graph_runner
        if not getattr(runner, "_memt_flash_capture_complete", False):
            return result
        # Native dp_attn.py:186-215 broadcasts max(is_extend_in_batch) and
        # min(can_cuda_graph): any prefill disables decode graph on ALL ranks.
        # Pure decode may return early on some ranks; never gather here then.
        if getattr(batch, "is_extend_in_batch", False) is not True:
            batch._memt_flash_prefill_allowed = False
            return result
        # Runs before the native is_extend/eligibility branch on EVERY rank,
        # including ranks converted from IDLE. Existing query consensus stays.
        try:
            local = replay_vote(
                runner, batch, rank=rank(), native_can_run=native_can_run
            )
            error = None
        except Exception as exc:
            local = ReplayVote(
                rank(),
                intent.dp_size,
                intent.capture_tokens,
                (),
                None,
                ("eligibility_error:" + type(exc).__name__,),
            )
            error = exc
        votes = gather(local)
        if any(
            any(r.startswith("eligibility_error:") for r in v.reasons) for v in votes
        ):
            emit({"event": "replay_admission_error", "rank": rank()})
            raise RuntimeError(
                "Flash eligibility failed on one or more ranks"
            ) from error
        agreement = agree_replay(votes, dp_size=intent.dp_size)
        batch._memt_graph_allowed = bool(
            getattr(batch, "_memt_graph_allowed", True) and agreement.allowed
        )
        batch._memt_flash_prefill_allowed = agreement.allowed
        batch._memt_flash_bucket = agreement.bucket if agreement.allowed else None
        _count(runner, "admissions" if agreement.allowed else "fallbacks")
        # Idle ranks vote but run no prefill tokens; count each decision on the
        # ranks that actually prefilled so buckets reflect real token counts.
        counts = local.original_counts
        if not counts or local.rank >= len(counts) or counts[local.rank] > 0:
            graph_stats.record(
                phase="prefill",
                key=len(batch.input_ids),
                gear=agreement.bucket if agreement.allowed else None,
                admitted=agreement.allowed,
                reasons=agreement.reasons,
            )
        if replay_observer is not None:
            replay_observer(
                {
                    "event": "replay_admission",
                    "rank": local.rank,
                    "allowed": agreement.allowed,
                    "bucket": agreement.bucket,
                    "reasons": agreement.reasons,
                    "original_counts": local.original_counts,
                }
            )
        return result

    @wraps(native_can_run)
    def can_run(self, batch):
        if _is_flash(self.model_runner):
            if not getattr(batch, "_memt_flash_prefill_allowed", False):
                return False
        return native_can_run(self, batch)

    model_runner_cls._prepare_eager_forward_batch = normalized
    runner_cls.can_run_graph = can_run


def _count(runner, name):
    key = "_memt_flash_" + name
    setattr(runner, key, getattr(runner, key, 0) + 1)


def replay_counters(runner):
    """On-demand host snapshot; no logging, tensor reads or synchronization.

    execute_returns counts native CPU returns even if a later observer fails.
    Submissions and returns do not verify CUDA completion or numerical quality.
    """
    names = (
        "backend_submissions",
        "execute_returns",
        "execution_errors",
        "admissions",
        "fallbacks",
    )
    return {name: getattr(runner, "_memt_flash_" + name, 0) for name in names}


def _attach_replay_counter(runner):
    """Install once after capture; no per-execute backend-method replacement."""
    native = runner.backend.replay
    runner._memt_flash_expected_tokens = None

    @wraps(native)
    def replay(shape_key, static_forward_batch, **kwargs):
        expected = runner._memt_flash_expected_tokens
        if expected is None or shape_key.size != expected:
            raise RuntimeError("Flash backend replay does not match admitted execution")
        _use_bucket_dp_layout(runner, static_forward_batch, expected)
        result = native(shape_key, static_forward_batch, **kwargs)
        _count(runner, "backend_submissions")
        return result

    runner.backend.replay = replay


def _use_bucket_dp_layout(runner, static_batch, bucket):
    """Present the captured DP geometry (bucket rows per rank) to replay.

    Captured segments already hold their capture-time DP tensors; this aligns
    the static batch and the DP buffer class state that eager break points read.
    global_num_tokens_for_logprob_* stay live: the eager logits tail gathers one
    row per request from them, independent of padding.
    """
    from sglang.srt.layers.dp_attention import set_dp_buffer_len

    dp_size = runner.dp_size
    cache = runner.__dict__.setdefault("_memt_flash_dp_tokens", {})
    tokens_gpu = cache.get(bucket)
    if tokens_gpu is None:
        device = static_batch.global_num_tokens_gpu.device
        tokens_gpu = cache[bucket] = _bucket_tensor(bucket, dp_size, device)
    static_batch.global_num_tokens_cpu = [bucket] * dp_size
    static_batch.global_num_tokens_gpu = tokens_gpu
    static_batch.global_dp_buffer_len = bucket * dp_size
    static_batch.dp_local_start_pos = static_batch.dp_local_num_tokens = None
    set_dp_buffer_len(bucket * dp_size, bucket, True, [bucket] * dp_size)


def _bucket_tensor(bucket, dp_size, device):
    import torch

    return torch.full((dp_size,), bucket, dtype=torch.int32, device=device)


def install_execute_evidence(runner_cls, emit, replay_observer=None):
    native = runner_cls.execute

    @wraps(native)
    def execute(self, batch, *args, **kwargs):
        if not _is_flash(self.model_runner):
            return native(self, batch, *args, **kwargs)
        if not (
            getattr(self, "_memt_flash_capture_complete", False)
            and getattr(batch, "_memt_flash_prefill_allowed", False)
        ):
            raise RuntimeError("Flash replay lacks capture/admission evidence")
        if self._memt_flash_expected_tokens is not None:
            raise RuntimeError("Flash replay cannot be reentered")
        tokens = getattr(batch, "_memt_flash_bucket", None)
        if tokens is None:
            raise RuntimeError("Flash replay lacks the agreed bucket")
        before = getattr(self, "_memt_flash_backend_submissions", 0)
        self._memt_flash_expected_tokens = tokens
        try:
            if replay_observer is not None:
                replay_observer({"event": "replay_enter", "tokens": tokens})
            result = native(self, batch, *args, **kwargs)
            submitted = getattr(self, "_memt_flash_backend_submissions", 0) - before
            if submitted < 1:
                raise RuntimeError(
                    "Flash runner returned without the admitted backend replay"
                )
            _count(self, "execute_returns")
            if replay_observer is not None:
                replay_observer(
                    {
                        "event": "replay_return",
                        "tokens": tokens,
                        "backend_replay_count": submitted,
                        "actual": {
                            "backend": "breakable",
                            "status": "replay_submitted",
                        },
                    }
                )
            return result
        except Exception as error:
            _count(self, "execution_errors")
            emit({"event": "replay_error", "error_type": type(error).__name__})
            raise
        finally:
            self._memt_flash_expected_tokens = None

    runner_cls.execute = execute
