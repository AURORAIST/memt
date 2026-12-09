"""Derive the KV-retention threshold from measured session-memory costs.

The placement question for a session that is about to be evicted is whether to
keep native KV, keep only the latent memory, or let the client replay. With

    L        context length in tokens
    p        probability the session returns within the retention horizon
    cp       prefill cost per token (recompute)
    kw, kr   KV capture and restore cost per token
    mw, mr   memory capture and restore cost (constant in L)
    bk, bm   KV bytes per token and memory bytes

the expected costs are

    recompute:      p * cp * L
    keep KV:        kw * L + p * kr * L
    keep memory:    mw + p * mr

so KV beats memory only below

    L* = (mw + p * mr) / (kw + p * kr)

and memory beats recompute above

    Lm = (mw + p * mr) / (p * cp)

This tool fits the slopes from a `cost_probe` result and reports the thresholds
and the winning arm at each measured context. It is a model, not a benchmark:
re-run the probe on the target hardware before trusting the crossover.

Usage:
    python -m tools.experiments.policy_model --probe results/cost-probe-*.json
    python -m tools.experiments.policy_model --cp 0.05 --kw 0.01 --kr 0.04 \
        --mw 5 --mr 4 --contexts 8192,24576 --return-prob 0.5
"""

import argparse
import glob
import json
from pathlib import Path

from .common import print_table, write_result


def _slope(points, fallback_scale):
    """Least-squares slope through (x, y); per-token average if one point."""
    if not points:
        return 0.0
    if len(points) == 1:
        x, y = points[0]
        return y / max(x, 1) * fallback_scale
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    denom = sum((x - mean_x) ** 2 for x, _ in points)
    if not denom:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / denom


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _load_probe(path):
    paths = sorted(glob.glob(path))
    if not paths:
        raise SystemExit(f"policy_model: no probe result matches {path!r}")
    data = json.loads(Path(paths[-1]).read_text())
    return paths[-1], data["rows"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe", default="tools/experiments/results/cost-probe-*.json"
    )
    parser.add_argument("--contexts", default="")
    parser.add_argument("--return-prob", type=float, default=0.5)
    parser.add_argument("--cp", type=float, default=None, help="prefill ms/token")
    parser.add_argument("--kw", type=float, default=None, help="KV capture ms/token")
    parser.add_argument("--kr", type=float, default=None, help="KV restore ms/token")
    parser.add_argument("--mw", type=float, default=None, help="memory capture ms")
    parser.add_argument("--mr", type=float, default=None, help="memory restore ms")
    args = parser.parse_args(argv)
    p = args.return_prob
    if not 0.0 <= p <= 1.0:
        raise SystemExit("policy_model: --return-prob must be in [0, 1]")

    if any(
        value is not None for value in (args.cp, args.kw, args.kr, args.mw, args.mr)
    ):
        missing = [
            name
            for name, value in (
                ("--cp", args.cp),
                ("--kw", args.kw),
                ("--kr", args.kr),
                ("--mw", args.mw),
                ("--mr", args.mr),
            )
            if value is None
        ]
        if missing:
            raise SystemExit(f"policy_model: manual mode needs {', '.join(missing)}")
        rows = [
            {"context": int(value)}
            for value in (args.contexts or "8192,24576").split(",")
            if value.strip()
        ]
        cp, kw, kr, mw, mr = args.cp, args.kw, args.kr, args.mw, args.mr
        source = "manual"
    else:
        source, probe_rows = _load_probe(args.probe)
        contexts = [row["context"] for row in probe_rows]
        cp = _slope([(r["context"], r["prefill_ms"]) for r in probe_rows], 1.0)
        kw = _slope([(r["context"], r["kv_capture_ms"]) for r in probe_rows], 1.0)
        kr = _slope([(r["context"], r["kv_restore_ms"]) for r in probe_rows], 1.0)
        mw = _mean([r["mem_capture_ms"] for r in probe_rows])
        mr = _mean([r["mem_restore_ms"] for r in probe_rows])
        if args.contexts:
            contexts = [int(v) for v in args.contexts.split(",") if v.strip()]
        rows = [{"context": context} for context in contexts]

    out = []
    for row in rows:
        context = row["context"]
        recompute = p * cp * context
        keep_kv = (kw + p * kr) * context
        keep_memory = mw + p * mr
        winner = min(
            (recompute, "recompute"),
            (keep_kv, "kv"),
            (keep_memory, "memory"),
        )[1]
        out.append(
            {
                "context": context,
                "recompute_ms": recompute,
                "keep_kv_ms": keep_kv,
                "keep_memory_ms": keep_memory,
                "winner": winner,
            }
        )

    denominator = kw + p * kr
    kv_memory_threshold = (mw + p * mr) / denominator if denominator else None
    memory_recompute_threshold = (mw + p * mr) / (p * cp) if p and cp else None
    result = {
        "source": source,
        "return_prob": p,
        "costs": {"cp": cp, "kw": kw, "kr": kr, "mw": mw, "mr": mr},
        "kv_memory_threshold_tokens": kv_memory_threshold,
        "memory_recompute_threshold_tokens": memory_recompute_threshold,
        "rows": out,
    }
    path = write_result("policy-model", result)
    print_table(
        out, ["context", "recompute_ms", "keep_kv_ms", "keep_memory_ms", "winner"]
    )
    print(
        f"KV vs memory crossover: {kv_memory_threshold} tokens; "
        f"memory vs recompute: {memory_recompute_threshold} tokens"
    )
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
