# 管理 Flash 的实验性数据并行预填充图。检查捕获条件、维护元数据地址，并让各进程一致决定是否重放。

"""Explicit DP4 Flash prefill capture gate and stable metadata repair.

Integration (launcher/worker wiring is deliberately separate):
1. Save FlashPrefillIntent BEFORE native ServerArgs resolution. Report both
   requested and resolved values AFTER resolution with prefill_identity().
2. Before DP normalization, veto graph padding for globally ineligible token
   counts so fallback keeps native eager shapes. After normalization and before
   graph/eager divergence, every DP rank
   produces replay_vote(), delegating native eligibility at most once when
   local prerequisites pass. All-gather those votes
   on the same CPU group on EVERY rank, including idle ranks. agree_replay()
   validates the complete rank set; restrict_batch() only adds a veto.
   Never add that collective inside a branch that only active ranks enter.

Use explicit_capture_config + validate_capture_request in the parent and
install_native_worker in every fresh worker. Native explicit JSON already
skips blanket auto-disable; this module rechecks all other audited native
predicates and bounds the experiment to explicit 512/1024/4096, DP4, A2A none.
The launcher defaults to 512/1024; 4096 requires an explicit gear request and
independent headroom, capture, replay and numerical checks, including any decode
graphs used alongside it. No default benefit or CUDA qualification is implied.
The native installation is not edited.
Padding: native MAX_LEN pads every rank to the global maximum
token count and load_batch pads that to the smallest captured gear, so all
ranks already run the same bucket. The pinned runner, however, keeps the
max-length DP metadata (global_num_tokens_*, global_dp_buffer_len) on the
static batch. Captured segments read their capture-time copies, but eager
break points between them read the static batch and the DP buffer class
state, so replay rewrites both to the bucket. A rank's own token count may be
anything up to the maximum, and an idle rank runs native's dummy request.
Original counts are still required: MAX_LEN turns an idle rank into a dummy
EXTEND, hiding zero counts from the native inactive-rank check.

Native keeps capture metadata and graph pool addresses alive. Replay repairs
the core/indexer page-table alias. Total capture-pool peak and numeric quality
must be measured by actual capture/replay. Bucket-expanded DP buffers remain
outside this initial scope. CPU tests do not qualify Torch 2.11 CUDA execution.

Production replay uses host counters only, with no added device synchronization
or per-batch logging. replay_observer(event) is an explicit external diagnostic
hook; it may synchronize on replay_return and must label that run accordingly.
Capture still synchronizes once before publishing its completion evidence.
"""

from memt_stack.inference.runtime.execution.flash_prefill.capture import capture_attempt
from memt_stack.inference.runtime.execution.flash_prefill.install import (
    install_native_worker,
    install_worker_hooks,
)
from memt_stack.inference.runtime.execution.flash_prefill.intent import (
    CAPTURE_TOKEN_GEARS,
    FlashPrefillIntent,
    explicit_capture_config,
    prefill_identity,
)
from memt_stack.inference.runtime.execution.flash_prefill.metadata import (
    metadata_addresses,
    refresh_metadata,
    scratch_observation,
)
from memt_stack.inference.runtime.execution.flash_prefill.replay import (
    ReplayAgreement,
    ReplayVote,
    agree_replay,
    replay_vote,
    restrict_batch,
)
from memt_stack.inference.runtime.execution.flash_prefill.replay_hooks import (
    replay_counters,
)
from memt_stack.inference.runtime.execution.flash_prefill.validation import (
    audited_native_validator,
    validate_capture_request,
)

__all__ = [
    "CAPTURE_TOKEN_GEARS",
    "FlashPrefillIntent",
    "ReplayAgreement",
    "ReplayVote",
    "agree_replay",
    "audited_native_validator",
    "capture_attempt",
    "explicit_capture_config",
    "install_native_worker",
    "install_worker_hooks",
    "metadata_addresses",
    "prefill_identity",
    "refresh_metadata",
    "replay_counters",
    "replay_vote",
    "restrict_batch",
    "scratch_observation",
    "validate_capture_request",
]
