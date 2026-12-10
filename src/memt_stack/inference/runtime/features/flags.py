# 实验开关的读取与重叠调度相位解析。

"""Opt-in experiment switches and overlap phases."""

import os


def enabled(name, *, environment=None):
    environment = os.environ if environment is None else environment
    value = environment.get(
        "MEMT_EXPERIMENT_" + name, "1" if name == "METADATA_CACHE" else "0"
    )
    if value not in ("0", "1"):
        raise ValueError(f"MEMT_EXPERIMENT_{name} must be 0 or 1")
    return value == "1"


def commit_chunk_policy(*, environment=None):
    """Reject requests for an extension that this core package does not install."""
    environment = os.environ if environment is None else environment
    policy = environment.get("MEMT_EXPERIMENT_COMMIT_CHUNK_POLICY", "atomic")
    if policy != "atomic":
        raise ValueError(
            "Continuous commit scheduling is provided by the separate global/tail extension"
        )
    return policy


def candidate_slots_per_transaction():
    """The atomic writer uses one private transaction candidate."""
    return 1


def native_flag(name, *, environment=None):
    """Use pinned SGLang's case-insensitive native boolean spelling."""
    environment = os.environ if environment is None else environment
    return str(environment.get(name, "0")).lower() in ("1", "true")


def overlap_phases():
    legacy = enabled("OVERLAP")
    decode_only = enabled("DECODE_ONLY_OVERLAP")
    if decode_only and not legacy:
        raise ValueError("DECODE_ONLY_OVERLAP requires legacy OVERLAP=1")
    phases = (False, True) if decode_only else (legacy, legacy)
    names = ("PREFILL_OVERLAP", "DECODE_OVERLAP")
    if any("MEMT_EXPERIMENT_" + name in os.environ for name in names):
        explicit = tuple(enabled(name) for name in names)
        if (legacy or decode_only) and explicit != phases:
            raise ValueError("Conflicting legacy and phase-specific overlap flags")
        phases = explicit
    return phases
