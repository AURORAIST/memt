# 捕获侧钩子：工作进程预检、真实捕获与元数据修复，以及归一化前保留 eager 形状。

"""Capture-side worker hooks."""

import hashlib
import inspect
import os
from functools import wraps
from pathlib import Path

from memt_stack.inference.runtime.execution.flash_prefill.capture import (
    _is_flash,
    capture_attempt,
)
from memt_stack.inference.runtime.execution.flash_prefill.intent import _counts
from memt_stack.inference.runtime.execution.flash_prefill.metadata import (
    refresh_metadata,
    scratch_observation,
)
from memt_stack.inference.runtime.execution.flash_prefill.replay import _replay_gear
from memt_stack.inference.runtime.execution.flash_prefill.validation import (
    _DSV4_SOURCE_SHA,
    validate_capture_request,
)


def _worker_preflight(runner, intent, memory):
    import torch

    mr = runner.model_runner
    attn = mr.attn_backend
    if os.environ.get("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "0").lower() not in (
        "0",
        "false",
    ):
        raise ValueError("Flash requires native scheduler all-rank synchronization")
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise ValueError("Flash capture requires NVIDIA CUDA")
    if (
        tuple(runner.capture_num_tokens) != intent.capture_tokens
        or not runner.use_captured_attn_metadata
        or not attn.use_captured_forward_metadata_for_breakable_cuda_graph
        or not callable(attn.init_forward_metadata_for_breakable_cuda_graph_capture)
        or not callable(attn.prepare_forward_metadata_for_breakable_cuda_graph_replay)
        # Native Flash top-k geometry, unrelated to removed C4 ordering flags.
        or attn.page_size != 256
        or attn.c4_topk != 512
        or getattr(mr, "hisparse_coordinator", None) is not None
        or not runner.require_mlp_tp_gather
        or getattr(runner.backend, "_debug_eager", False)
    ):
        raise ValueError("Flash worker capture protocol/layout unsupported")
    capacity = attn.req_to_token.shape[1]
    if attn.MAX_SEQ_LEN_FOR_CAPTURE != capacity:
        raise ValueError("Capture context capacity differs from KV table")
    # Native capture_prepare places the whole gear in one dummy request, even
    # when real replay will use eight 512-token requests per rank for BS32.
    if max(intent.capture_tokens) > capacity:
        raise ValueError("Capture gear exceeds the single-request context capacity")
    source = Path(inspect.getfile(type(attn))).read_bytes()
    if hashlib.sha256(source).hexdigest() != _DSV4_SOURCE_SHA:
        raise ValueError("DSV4 source changed; metadata adapter requires review")
    return {
        **scratch_observation(
            max(intent.capture_tokens),
            context_capacity=capacity,
            free_bytes=memory()["free_bytes"],
        ),
        "metadata_source_sha256": _DSV4_SOURCE_SHA,
    }


def install_capture_hook(
    intent, runner_cls, gather, emit, synchronize, memory, replay_observer=None
):
    native = runner_cls.capture

    @wraps(native)
    def capture(self):
        if not _is_flash(self.model_runner):
            return native(self)
        error = None
        try:
            receipt = validate_capture_request(self.model_runner.server_args, intent)
            scratch = _worker_preflight(self, intent, memory)
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            receipt, scratch = {}, {}
        vote = {
            "error": error,
            "tokens": intent.capture_tokens,
            "dp_size": intent.dp_size,
            "context_capacity": scratch.get("context_capacity"),
            "metadata_source_sha256": scratch.get("metadata_source_sha256"),
        }
        votes = gather(vote)
        if (
            len(votes) != intent.dp_size
            or any(v["error"] for v in votes)
            or any(
                v["tokens"] != intent.capture_tokens or v["dp_size"] != intent.dp_size
                for v in votes
            )
            or any(
                v.get("context_capacity") != vote["context_capacity"]
                or v.get("metadata_source_sha256") != vote["metadata_source_sha256"]
                for v in votes
            )
        ):
            emit({"event": "capture_preflight_rejected", "votes": votes})
            raise RuntimeError("Flash capture preflight rejected on one or more ranks")
        emit(
            {
                "event": "capture_gate",
                **receipt,
                **scratch,
                "replay_observer_enabled": replay_observer is not None,
            }
        )
        attn = self.model_runner.attn_backend
        attn._memt_flash_metadata_adapter = True
        self._memt_flash_capture_complete = False
        result = capture_attempt(
            self,
            intent,
            lambda: native(self),
            emit=emit,
            synchronize=synchronize,
            memory=memory,
        )
        from memt_stack.inference.runtime.execution.flash_prefill.replay_hooks import (
            _attach_replay_counter,
        )

        _attach_replay_counter(self)
        self._memt_flash_capture_complete = True
        return result

    runner_cls.capture = capture


def install_metadata_hook(attention_cls):
    native = attention_cls.prepare_forward_metadata_for_breakable_cuda_graph_replay

    @wraps(native)
    def refresh(self, metadata, batch, *args, **kwargs):
        def call():
            return native(self, metadata, batch, *args, **kwargs)

        if not getattr(self, "_memt_flash_metadata_adapter", False):
            return call()
        return refresh_metadata(metadata, call)

    attention_cls.prepare_forward_metadata_for_breakable_cuda_graph_replay = refresh


def preserve_eager_padding(model_runner, batch, intent):
    if (
        not _is_flash(model_runner)
        or getattr(batch, "is_extend_in_batch", False) is not True
    ):
        return
    runner = getattr(model_runner, "prefill_cuda_graph_runner", None)
    if not getattr(runner, "_memt_flash_capture_complete", False):
        return
    counts = _counts(getattr(batch, "original_global_num_tokens_cpu", None))
    effective = _counts(getattr(batch, "global_num_tokens_cpu", None))
    # Native prepare_mlp_sync_batch forces MAX_LEN before the replay vote.
    # Rejecting later would retain padded dummy rows and changed GEMM/collective
    # shapes even though the batch executes eagerly, so predictable fallbacks
    # are vetoed here and keep native SUM_LEN eager shapes. The counts and the
    # mixed-phase flag are already shared by every DP rank; no local
    # eligibility or new collective belongs here.
    if (
        len(counts) != intent.dp_size
        or effective != counts
        # The MemT world vote ran before normalization: a commit (or any
        # non-query) on some rank, or a mixed prefill/decode round, will run
        # eagerly, so it must keep native SUM_LEN shapes rather than MAX_LEN
        # dummy rows that change the committed rank's MoE workload.
        or not getattr(batch, "_memt_graph_allowed", True)
        or getattr(batch, "_memt_dp_phase_mixed", False)
        or _replay_gear(max(counts), intent.capture_tokens) is None
    ):
        batch.can_run_dp_breakable_cuda_graph = False
