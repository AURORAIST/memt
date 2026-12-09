"""Report and validate MemT capacity for a checkpoint before allocating pools.

Usage:
    python tools/capacity_report.py --checkpoint /models/MemT-1.0-Nano \
        --sessions 8 --commits 2 --gpu-budget-gb 32

    # 1000 logical sessions, only 64 may hold bytes at once
    python tools/capacity_report.py --sessions 1000 --materialized 64 --commits 2

    # Host residency: GPU slots are physical, so declare them explicitly
    python tools/capacity_report.py --checkpoint /models/MemT-1.0-Nano \
        --sessions 1000 --materialized 64 --commits 2 \
        --host-slots 66 --gpu-slots 2 --gpu-budget-gb 32
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memt_stack.inference.models.qwen35.config import parse_memory_config  # noqa: E402
from memt_stack.inference.runtime.state.capacity import (  # noqa: E402
    GIB,
    format_report,
    plan_capacity,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="trained memory checkpoint")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument(
        "--materialized",
        type=int,
        default=None,
        help="states holding bytes at once (default: --sessions); empty sessions wait",
    )
    parser.add_argument("--commits", type=int, default=1)
    parser.add_argument(
        "--gpu-slots",
        type=int,
        default=None,
        help="declared physical GPU slots; overrides the materialized-state derivation",
    )
    parser.add_argument(
        "--host-slots",
        type=int,
        default=0,
        help="Host residency slots; nonzero enables Host residency",
    )
    parser.add_argument("--staging-mb", type=int, default=64)
    parser.add_argument(
        "--state-layout",
        choices=("contiguous", "paged"),
        default="paged",
    )
    parser.add_argument("--gpu-budget-gb", type=float, default=None)
    parser.add_argument("--host-budget-gb", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="emit the raw report")
    args = parser.parse_args(argv)
    materialized = args.sessions if args.materialized is None else args.materialized
    if not 1 <= materialized <= args.sessions:
        print(
            "ERROR: --materialized must be between 1 and --sessions",
            file=sys.stderr,
        )
        return 1
    if args.host_slots and args.gpu_slots is None:
        print("ERROR: Host residency requires explicit --gpu-slots", file=sys.stderr)
        return 1
    # Mirrors validate_residency_config: every tier must cover all in-flight
    # commit candidates plus at least one materialized state.
    for name, slots in (
        ("--gpu-slots", args.gpu_slots),
        ("--host-slots", args.host_slots),
    ):
        if slots and slots < args.commits + 1:
            print(
                f"ERROR: {name} must cover {args.commits} in-flight commits "
                "plus one materialized state",
                file=sys.stderr,
            )
            return 1
    if args.host_slots and args.host_slots < materialized + args.commits:
        print(
            f"ERROR: Host capacity {args.host_slots} must cover {materialized} "
            f"materialized states + {args.commits} transaction candidates",
            file=sys.stderr,
        )
        return 1
    if args.checkpoint is None:
        shapes = {
            layer: (1, args.heads, args.dim, args.dim) for layer in range(args.layers)
        }
    else:
        config = parse_memory_config(
            json.loads((Path(args.checkpoint) / "config.json").read_text())
        )
        shapes = config.state_shapes
    report = plan_capacity(
        shapes,
        sessions=args.sessions,
        inflight_commits=args.commits,
        materialized=materialized,
        host_slots=args.host_slots,
        gpu_slots=args.gpu_slots,
        state_layout=args.state_layout,
        staging_bytes=(args.staging_mb << 20) if args.host_slots else 0,
        gpu_budget_bytes=None
        if args.gpu_budget_gb is None
        else int(args.gpu_budget_gb * GIB),
        host_budget_bytes=None
        if args.host_budget_gb is None
        else int(args.host_budget_gb * GIB),
    )
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(format_report(report))
    problems = report.problems()
    for problem in problems:
        print(f"ERROR: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
