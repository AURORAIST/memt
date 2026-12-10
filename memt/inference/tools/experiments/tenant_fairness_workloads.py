"""Deterministic multi-tenant workload matrix generator for U6.7.

The emitted JSONL is an input workload specification only. It does not
simulate admission, borrowing, reclaim, fairness, or performance outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


PATTERNS = ("steady", "burst", "zipf")
DEFAULT_TENANT_COUNTS = (2, 4, 8, 16)


def _tenant_for_step(rng: random.Random, tenants: list[str], pattern: str, step: int) -> str:
    if pattern == "steady":
        return tenants[step % len(tenants)]
    if pattern == "burst":
        # Each burst targets one tenant; the hot tenant rotates deterministically.
        hot = tenants[(step // 32) % len(tenants)]
        return hot if step % 8 else tenants[(step // 8) % len(tenants)]
    if pattern == "zipf":
        rank = min(len(tenants) - 1, int(rng.paretovariate(1.25)) - 1)
        return tenants[rank]
    raise ValueError(f"unsupported pattern: {pattern}")


def generate_tenant_workload(
    *,
    tenant_count: int = 2,
    steps: int = 1024,
    access_pattern: str = "steady",
    seed: int = 7,
    page_count: int = 64,
    demand_multiplier: int = 2,
    weights: list[int] | None = None,
) -> list[dict]:
    if type(tenant_count) is not int or tenant_count < 2:
        raise ValueError("tenant_count must be an integer >= 2")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(page_count) is not int or page_count < 1:
        raise ValueError("page_count must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(demand_multiplier) is not int or demand_multiplier < 1:
        raise ValueError("demand_multiplier must be a positive integer")
    if access_pattern not in PATTERNS:
        raise ValueError(f"access_pattern must be one of {PATTERNS}")
    if weights is None:
        weights = [1] * tenant_count
    if len(weights) != tenant_count or any(type(w) is not int or w < 1 for w in weights):
        raise ValueError("weights must contain one positive integer per tenant")

    rng = random.Random(seed)
    tenants = [f"tenant-{i:02d}" for i in range(tenant_count)]
    tenant_weights = dict(zip(tenants, weights))
    trace = []
    for step in range(steps):
        tenant = _tenant_for_step(rng, tenants, access_pattern, step)
        page = rng.randrange(page_count) if access_pattern != "steady" else step % page_count
        phase = "burst" if access_pattern == "burst" and (step // 32) % 2 == 0 else "steady"
        if access_pattern == "burst":
            arrival_ns = (step // 8) * 1_000_000
        else:
            arrival_ns = (step // tenant_count) * 1_000_000
        page_owner = tenants[(page + 1) % len(tenants)]
        trace.append({
            "seq": step,
            "request_id": f"{seed}:{step}",
            "arrival_ns": arrival_ns,
            "op": "read",
            "tenant_id": tenant,
            "page_owner_tenant_id": page_owner,
            "page_id": page,
            "phase": phase,
            "demand_bytes": demand_multiplier,
            "weight": weights[int(tenant.split("-")[1])],
            "tenant_weights": tenant_weights,
            "seed": seed,
        })
    return trace


def _digest(trace: list[dict]) -> str:
    payload = "".join(
        json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
        for event in trace
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def write_matrix(
    output_dir: Path,
    *,
    tenant_counts: tuple[int, ...] = DEFAULT_TENANT_COUNTS,
    steps: int = 1024,
    patterns: tuple[str, ...] = PATTERNS,
    seed: int = 7,
    page_count: int = 64,
    demand_multiplier: int = 2,
) -> dict:
    cases = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for tenant_count in tenant_counts:
        if tenant_count < 2:
            raise ValueError("all tenant counts must be >= 2")
        weights = [1 + (i % 4) for i in range(tenant_count)]
        for pattern in patterns:
            trace = generate_tenant_workload(
                tenant_count=tenant_count,
                steps=steps,
                access_pattern=pattern,
                seed=seed,
                page_count=page_count,
                demand_multiplier=demand_multiplier,
                weights=weights,
            )
            case_id = f"u67-t{tenant_count}-{pattern}-s{seed}"
            trace_name = f"{case_id}.jsonl"
            with (output_dir / trace_name).open("w", encoding="utf-8") as stream:
                for event in trace:
                    stream.write(json.dumps(event, sort_keys=True) + "\n")
            cases.append({
                "case_id": case_id,
                "tenant_count": tenant_count,
                "access_pattern": pattern,
                "seed": seed,
                "steps": steps,
                "page_count": page_count,
                "demand_multiplier": demand_multiplier,
                "weights": weights,
                "operation_count": len(trace),
                "trace_file": trace_name,
                "trace_sha256": _digest(trace),
                "measurement_kind": "workload_specification",
            })
    manifest = {
        "schema_version": 1,
        "experiment": "u6.7_multi_tenant_workload_matrix",
        "measurement_kind": "workload_specification",
        "tenant_counts": list(tenant_counts),
        "patterns": list(patterns),
        "seed": seed,
        "cases": cases,
        "outcomes_included": False,
    }
    (output_dir / "u67_workload_matrix.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tenant-counts", type=int, nargs="+", default=list(DEFAULT_TENANT_COUNTS))
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--patterns", choices=PATTERNS, nargs="+", default=list(PATTERNS))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--page-count", type=int, default=64)
    parser.add_argument("--demand-multiplier", type=int, default=2)
    args = parser.parse_args(argv)
    manifest = write_matrix(
        args.output_dir,
        tenant_counts=tuple(args.tenant_counts),
        steps=args.steps,
        patterns=tuple(args.patterns),
        seed=args.seed,
        page_count=args.page_count,
        demand_multiplier=args.demand_multiplier,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
