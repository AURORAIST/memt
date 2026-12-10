# 数值层级解析与严格可复现开关校验。

"""Numerics tier resolution and validation."""

import os

from memt_stack.inference.runtime.features.flags import enabled, native_flag

# Numerics tiers, the Flash capture-ownership gate and the stable-C4
# selector require the bundled SGLang patch, so they ship with it.


NUMERICS_TIERS = ("auto", "fast", "strict")
# These switches select the optional DSV4 reproducibility profile. Tensor
# lifetime and replay buffer geometry are enforced independently of this policy.
STRICT_NUMERICS_SWITCHES = (
    "SGLANG_DSV4_DETERMINISTIC_PROFILE",
    "SGLANG_DSV4_MHC_FIXED_SPLITS",
    "SGLANG_DSV4_ISOLATE_PREFILL_DECODE",
    "SGLANG_DSV4_MOE_COMBINE_FP32",
)


def numerics_tier(*, environment=None, args=None, model=None):
    """Resolved numerics tier.

    `auto` (default) reports what the requested switches actually amount to, so a
    configuration written before this option existed keeps starting and is
    labelled honestly. Partial arithmetic profiles resolve to `custom` and make
    no batch-invariance claim. Only an explicit `fast`/`strict` can fail validation.
    """
    environment = os.environ if environment is None else environment
    value = environment.get("MEMT_NUMERICS", "auto")
    if value not in NUMERICS_TIERS:
        raise ValueError("MEMT_NUMERICS must be one of %s" % (NUMERICS_TIERS,))
    if value != "auto":
        return value
    requested = (
        [] if model == "memt-nano" else strict_numerics_pending(environment=environment)
    )
    flag = (
        bool(getattr(args, "enable_deterministic_inference", False)) if args else False
    )
    if model == "memt-nano" or (model is None and not requested):
        return "strict" if flag else "fast"
    stable_selection = model != "memt-flash" or enabled(
        "C4_STABLE_TOPK", environment=environment
    )
    if flag and len(requested) == len(STRICT_NUMERICS_SWITCHES) and stable_selection:
        return "strict"
    return "custom" if requested or flag else "fast"


def strict_numerics_pending(*, environment=None):
    """Active DSV4 arithmetic switches, independent of replay buffer safety."""
    environment = os.environ if environment is None else environment
    result = []
    for name in STRICT_NUMERICS_SWITCHES:
        if name == "SGLANG_DSV4_MHC_FIXED_SPLITS":
            # The dependency reads this only under the deterministic profile,
            # and then activates on presence and raises on a non-positive value
            # (patch hunk for _compute_num_split_for_mhc_pre). Swallowing the
            # parse here reported a tier the kernel would refuse later, inside
            # the first forward, after the weights were already resident.
            value = environment.get(name)
            if value is None:
                continue
            active = value.lstrip("+").isdecimal() and int(value) > 0
            if not active and native_flag(
                "SGLANG_DSV4_DETERMINISTIC_PROFILE", environment=environment
            ):
                raise ValueError(
                    f"{name}={value!r} is not a positive integer; the "
                    "deterministic profile rejects it in the mHC kernel"
                )
        else:
            active = native_flag(name, environment=environment)
        if active:
            result.append(name)
    return result


def validate_numerics_tier(args, *, environment=None, model=None):
    """Reject a strict-only request made under `fast` instead of dropping it silently."""
    environment = os.environ if environment is None else environment
    requested = (
        [] if model == "memt-nano" else strict_numerics_pending(environment=environment)
    )
    flag = bool(getattr(args, "enable_deterministic_inference", False))
    declared = environment.get("MEMT_NUMERICS", "auto")
    tier = numerics_tier(environment=environment, args=args, model=model)
    if declared == "auto":
        # Nothing was asserted, so nothing can contradict: report and move on.
        return tier
    if tier == "strict":
        switches = () if model == "memt-nano" else STRICT_NUMERICS_SWITCHES
        missing = [name for name in switches if name not in requested]
        if model == "memt-flash" and not enabled(
            "C4_STABLE_TOPK", environment=environment
        ):
            missing.append("MEMT_EXPERIMENT_C4_STABLE_TOPK")
        if missing or not flag:
            raise ValueError(
                "MEMT_NUMERICS=strict requires --enable-deterministic-inference"
                + (" and " + ", ".join(missing) if missing else "")
            )
        return tier
    if flag or requested:
        raise ValueError(
            "MEMT_NUMERICS=fast does not accept %s; set MEMT_NUMERICS=strict to keep "
            "round-to-round reproducibility, or remove them to run faster"
            % ", ".join(
                requested + (["--enable-deterministic-inference"] if flag else [])
            )
        )
    return tier
