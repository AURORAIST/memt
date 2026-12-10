# 保存服务端的会话容量、并发提交数和 KV 预算配置，也定义控制超时与请求大小限制。

"""Deployment capacity, control policy, and server protocol limits.

Wire-format values shared with the client are in memt_stack.inference.protocol.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

# Tokenizer -> worker control round trip.
CONTROL_TIMEOUT_SECONDS = 180
# Wait for a cancelled or finished request to leave the worker (and its KV).
RETIRE_TIMEOUT_SECONDS = 30
RETIRE_POLL_SECONDS = 0.01
# String arguments of /memt/control (lease, transaction, request ID, file).
MAX_CONTROL_ARGUMENT_LENGTH = 512
# Commit requests per transaction before it must be published or aborted.
MAX_TRANSACTION_RECEIPTS = 1024
# Snapshot file names: [A-Za-z0-9_.-]{1,MAX_SNAPSHOT_NAME_LENGTH}.safetensors.
MAX_SNAPSHOT_NAME_LENGTH = 120
# Largest single SSE event accepted from the native stream.
MAX_SSE_EVENT_BYTES = 16 * 1024 * 1024


def control_timeout_seconds():
    """Deployment timeout; independent of model structure and memory capacity."""
    value = float(
        os.environ.get("MEMT_CONTROL_TIMEOUT_SECONDS", CONTROL_TIMEOUT_SECONDS)
    )
    if not math.isfinite(value) or value <= 0:
        raise ValueError("MEMT_CONTROL_TIMEOUT_SECONDS must be finite and positive")
    return value


def kv_retain_max_tokens():
    """Hard cap on the captured KV prefix; ``0`` disables the cap."""
    raw = os.environ.get("MEMT_KV_RETAIN_MAX_TOKENS", "0") or "0"
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError("MEMT_KV_RETAIN_MAX_TOKENS must be an integer") from error
    if value < 0:
        raise ValueError("MEMT_KV_RETAIN_MAX_TOKENS must be nonnegative")
    return value


def kv_sync():
    """``1`` writes the evicted KV file inline instead of on a writer thread."""
    return os.environ.get("MEMT_KV_SYNC", "0") == "1"


def state_directory():
    """Server-owned directory for snapshots, KV copies and continuation data."""
    return os.environ.get("MEMT_STATE_DIRECTORY") or None


def state_backend():
    """Optional snapshot backend; ``None`` keeps the default safetensors file."""
    return os.environ.get("MEMT_STATE_BACKEND") or None


def decision_log_directory(config):
    """Per-group journal directory; the environment overrides the HF value.

    A shared directory is enough: each attention TP group writes its own file
    named after the group's first global rank.
    """
    return os.environ.get("MEMT_DECISION_LOG_DIRECTORY") or (
        config.decision_log_directory
    )


@dataclass(frozen=True)
class RuntimeConfig:
    max_sessions_per_rank: int = 1
    max_inflight_commits_per_rank: int = 1
    min_kv_tokens: int = 1
    gpu_state_slots: int | None = None
    host_state_capacity: int = 0
    host_state_max_bytes: int = 0
    host_state_reserve_bytes: int = 1 << 30
    host_state_backing: str = ""
    # Physical allocation only; both layouts execute through MatrixStep.
    state_layout: str = "paged"
    decision_log_directory: str = ""
    # Resource budgets, not an alternative execution path. A nonzero HBM
    # limit keeps authoritative pages in Host and reuses bounded GPU windows.
    matrix_hbm_bytes: int = 0
    matrix_host_bytes: int = 0
    matrix_window_bytes: int = 0
    matrix_buffers: int = 1
    matrix_max_tokens: int = 256
    # Per-tenant resource profile. Empty ``tenants`` keeps the single-tenant
    # default: no admission gate and no accounting change.
    tenant_budget_bytes: int = 0
    tenants: tuple[tuple[str, int, int, float | None], ...] = ()
    tenant_sessions: tuple[tuple[str, str], ...] = ()
    tenant_default_id: str = ""
    # D0 coordinated external state provider, mutually exclusive with legacy
    # resident/streaming pools. Zero budgets preserve the original mode.
    coordinated_hbm_bytes: int = 0
    coordinated_host_bytes: int = 0
    coordinated_ssd_bytes: int = 0
    coordinated_max_running_requests: int = 1
    coordinated_host_vabp: bool = False
    coordinated_resident_query: bool = False
    coordinated_head_vabp: bool = False
    coordinated_pipeline_depth: int = 1
    coordinated_pinned_bytes: int = 0
    coordinated_cot: bool = False

    @property
    def coordinated_native(self):
        return self.coordinated_hbm_bytes > 0

    def __post_init__(self):
        if self.state_layout not in ("contiguous", "paged"):
            raise ValueError("memt_runtime.state_layout must be contiguous or paged")
        if not isinstance(self.decision_log_directory, str):
            raise ValueError("memt_runtime.decision_log_directory must be a string")
        for name in (
            "max_sessions_per_rank",
            "max_inflight_commits_per_rank",
            "min_kv_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"memt_runtime.{name} must be a positive integer")
        self._validate_tenants()
        coordinated = (self.coordinated_hbm_bytes, self.coordinated_host_bytes,
                       self.coordinated_ssd_bytes)
        if any(type(n) is not int or n < 0 for n in coordinated):
            raise ValueError("Coordinated budgets must be nonnegative integers")
        limit = self.coordinated_max_running_requests
        if type(limit) is not int or not 1 <= limit <= self.max_sessions_per_rank:
            raise ValueError("Coordinated running request limit must fit the logical session capacity")
        if type(self.coordinated_host_vabp) is not bool:
            raise ValueError("coordinated_host_vabp must be boolean")
        if self.coordinated_host_vabp and (limit < 2 or not all(coordinated)):
            raise ValueError("Host VABP requires coordinated batch execution")
        for name in ("coordinated_resident_query", "coordinated_head_vabp", "coordinated_cot"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        depth = self.coordinated_pipeline_depth
        pinned = self.coordinated_pinned_bytes
        if type(depth) is not int or depth not in (1, 2, 4):
            raise ValueError("Coordinated pipeline depth must be one, two or four")
        if type(pinned) is not int or pinned < 0:
            raise ValueError("Coordinated pinned budget must be nonnegative")
        if (self.coordinated_resident_query or self.coordinated_head_vabp
                or self.coordinated_cot or depth == 2 or pinned) and not all(coordinated):
            raise ValueError("U4 options require all three coordinated state budgets")
        if self.coordinated_head_vabp and (limit < 2 or not self.coordinated_resident_query):
            raise ValueError("Head VABP requires coordinated batch and resident execution")
        if self.coordinated_cot and not self.coordinated_resident_query:
            raise ValueError("Coordinated COT requires accounted resident execution")
        if depth >= 2 and not pinned:
            raise ValueError("Coordinated multi-slot pipeline requires a pinned budget")
        # The existing unified Host entitlement is deliberately conservative:
        # cache and staging compete within half of the remaining pageable
        # budget; the other half remains available to transient CPU reads.
        if pinned > (self.coordinated_host_bytes - pinned) // 2:
            raise ValueError("Coordinated pinned budget exceeds the Host entitlement")
        if limit > 1 and not all(coordinated):
            raise ValueError("Coordinated batching requires all three state budgets")
        if any(coordinated):
            if not all(coordinated) or not self.tenants:
                raise ValueError("Coordinated native mode requires all three budgets and explicit tenants")
            if (self.host_state_capacity or self.matrix_hbm_bytes or self.matrix_host_bytes
                    or self.matrix_window_bytes or self.state_layout != "paged"):
                raise ValueError("Coordinated native mode owns all state storage")
            if self.gpu_state_slots is not None and self.gpu_state_slots < (
                self.max_sessions_per_rank + self.max_inflight_commits_per_rank
            ):
                raise ValueError("Coordinated native mode requires logical slots for all sessions and candidates")
            if sum(entry[1] for entry in self.tenants) > min(
                self.coordinated_hbm_bytes, (self.coordinated_host_bytes - pinned) // 2,
                self.coordinated_ssd_bytes,
            ):
                raise ValueError("Tenant reserved floors exceed a coordinated pool")
        for name in ("matrix_hbm_bytes", "matrix_host_bytes", "matrix_window_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative byte budget")
        if self.matrix_buffers not in (1, 2) or type(self.matrix_buffers) is not int:
            raise ValueError("matrix_buffers must be one or two")
        if type(self.matrix_max_tokens) is not int or self.matrix_max_tokens < 1:
            raise ValueError("matrix_max_tokens must be positive")
        if self.matrix_window_bytes % 4:
            raise ValueError("Matrix windows must align to FP32 elements")
        if self.matrix_hbm_bytes and (
            not self.matrix_host_bytes or not self.matrix_window_bytes
            or self.matrix_hbm_bytes < (self.matrix_buffers + 8) * self.matrix_window_bytes
        ):
            raise ValueError("Streaming budgets must cover Host, GPU windows and execution scratch")
        if self.matrix_hbm_bytes and self.host_state_capacity:
            raise ValueError("Page streaming owns its Host tier; whole-state Host caching is a separate budget policy")
        from memt_stack.inference.runtime.residency.config import validate_residency_config

        validate_residency_config(self)

    def _validate_tenants(self):
        if type(self.tenant_budget_bytes) is not int or self.tenant_budget_bytes < 0:
            raise ValueError(
                "memt_runtime.tenant_budget_bytes must be a nonnegative integer"
            )
        tenants = tuple(tuple(entry) for entry in self.tenants)
        if any(
            len(entry) != 4
            or not isinstance(entry[0], str)
            or not entry[0]
            or type(entry[1]) is not int
            or entry[1] < 0
            or type(entry[2]) is not int
            or entry[2] < 0
            or (
                entry[3] is not None
                and (type(entry[3]) not in (int, float) or entry[3] <= 0)
            )
            for entry in tenants
        ):
            raise ValueError(
                "memt_runtime.tenants requires (id, reserved, borrow_limit, timeout)"
            )
        identities = [entry[0] for entry in tenants]
        if len(set(identities)) != len(identities):
            raise ValueError("memt_runtime.tenants requires unique identities")
        if tenants and (
            self.tenant_budget_bytes <= 0 or self.tenant_default_id not in identities
        ):
            raise ValueError(
                "Tenants require tenant_budget_bytes and a registered "
                "tenant_default_id"
            )
        sessions = tuple(tuple(entry) for entry in self.tenant_sessions)
        if any(
            len(entry) != 2
            or not all(isinstance(value, str) and value for value in entry)
            or entry[1] not in identities
            for entry in sessions
        ):
            raise ValueError(
                "memt_runtime.tenant_sessions requires (session, registered tenant)"
            )
        if len({entry[0] for entry in sessions}) != len(sessions):
            raise ValueError("memt_runtime.tenant_sessions requires unique sessions")
        object.__setattr__(self, "tenants", tenants)
        object.__setattr__(self, "tenant_sessions", sessions)

    @classmethod
    def from_hf_config(cls, hf_config) -> "RuntimeConfig":
        # SGLang v0.5.16 (fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1):
        # configs/model_config.py:274-291 keeps the outer HF config;
        # utils/hf_transformers/config.py:256-257 applies a shallow update.
        # Never read runtime fields from memt or from a nested text_config.
        value = (
            hf_config.get("memt_runtime")
            if isinstance(hf_config, Mapping)
            else getattr(hf_config, "memt_runtime", None)
        )
        if not isinstance(value, Mapping):
            raise ValueError("HF config requires a top-level memt_runtime object")
        expected = {field.name for field in fields(cls)}
        required = {
            "max_sessions_per_rank",
            "max_inflight_commits_per_rank",
            "min_kv_tokens",
        }
        missing, unknown = required - value.keys(), value.keys() - expected
        if missing or unknown:
            raise ValueError(
                "Invalid memt_runtime fields: "
                f"missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
            )
        return cls(**value)
