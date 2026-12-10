"""Deterministic matrix-memory workload traces for U5.3.

This module describes operations; it does not execute them against a runtime.
The resulting JSONL is a replayable workload specification, not performance data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

UPDATE_MODES = ("fixed", "append", "resize", "sparse", "local", "full")
ACCESS_PATTERNS = ("steady", "burst", "zipf")


def _pick_page(rng: random.Random, page_count: int, pattern: str, step: int) -> int:
    if page_count < 1:
        raise ValueError("page_count must be positive")
    if pattern == "steady":
        return step % page_count
    if pattern == "burst":
        # Repeated hot window followed by a deterministic cold sweep.
        hot = max(1, min(page_count, max(2, page_count // 8)))
        if (step // 16) % 2 == 0:
            return rng.randrange(hot)
        return (step * 7) % page_count
    if pattern == "zipf":
        # Bounded Zipf-like popularity without a NumPy dependency.
        rank = min(page_count - 1, int(rng.paretovariate(1.35)) - 1)
        return rank
    raise ValueError(f"unsupported access pattern: {pattern}")


def generate_matrix_workload(
    *,
    initial_pages: int = 64,
    steps: int = 256,
    update_mode: str = "fixed",
    access_pattern: str = "steady",
    seed: int = 7,
    patch_every: int = 0,
) -> list[dict[str, Any]]:
    """Generate deterministic read/update/patch operations over logical pages."""
    if type(initial_pages) is not int or initial_pages < 1:
        raise ValueError("initial_pages must be a positive integer")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(patch_every) is not int or patch_every < 0:
        raise ValueError("patch_every must be a non-negative integer")
    if update_mode not in UPDATE_MODES:
        raise ValueError(f"update_mode must be one of {UPDATE_MODES}")
    if access_pattern not in ACCESS_PATTERNS:
        raise ValueError(f"access_pattern must be one of {ACCESS_PATTERNS}")

    rng = random.Random(seed)
    page_count = initial_pages
    generation = 0
    trace: list[dict[str, Any]] = []

    def emit(op: str, *, page: int | None = None, count: int | None = None) -> None:
        trace.append(
            {
                "seq": len(trace),
                "op": op,
                "page": page,
                "count": count,
                "logical_pages_before": page_count,
                "generation": generation,
                "payload_seed": seed * 1_000_003 + len(trace),
            }
        )

    for step in range(steps):
        if patch_every and step > 0 and step % patch_every == 0:
            emit("patch_invalidate")
            generation += 1
            emit("rebuild")
        page = _pick_page(rng, page_count, access_pattern, step)

        if update_mode == "fixed":
            emit("read", page=page)
        elif update_mode == "append":
            emit("append", count=1)
            page_count += 1
            emit("read", page=page_count - 1)
        elif update_mode == "resize":
            target = max(1, initial_pages + ((step % 7) - 3) * max(1, initial_pages // 16))
            emit("resize", count=target)
            page_count = target
            emit("read", page=min(page, page_count - 1))
        elif update_mode == "sparse":
            emit("write_sparse", page=page)
            emit("read", page=page)
        elif update_mode == "local":
            emit("write_page", page=page)
            neighbor = (page + 1) % page_count
            emit("write_page", page=neighbor)
            emit("read", page=page)
        else:  # full
            emit("write_all", count=page_count)
            emit("read", page=page)

    return trace


def trace_sha256(trace: list[dict[str, Any]]) -> str:
    encoded = "".join(
        json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n"
        for item in trace
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_workload(
    output_dir: Path,
    *,
    initial_pages: int,
    steps: int,
    update_mode: str,
    access_pattern: str,
    seed: int,
    patch_every: int,
) -> dict[str, Any]:
    trace = generate_matrix_workload(
        initial_pages=initial_pages,
        steps=steps,
        update_mode=update_mode,
        access_pattern=access_pattern,
        seed=seed,
        patch_every=patch_every,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "matrix_workload.jsonl"
    with trace_path.open("w", encoding="utf-8") as stream:
        for event in trace:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "measurement_kind": "workload_specification",
        "initial_pages": initial_pages,
        "steps": steps,
        "update_mode": update_mode,
        "access_pattern": access_pattern,
        "seed": seed,
        "patch_every": patch_every,
        "operation_count": len(trace),
        "trace_sha256": trace_sha256(trace),
        "trace_file": trace_path.name,
    }
    (output_dir / "workload_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-pages", type=int, default=64)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--update-mode", choices=UPDATE_MODES, default="fixed")
    parser.add_argument("--access-pattern", choices=ACCESS_PATTERNS, default="steady")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--patch-every", type=int, default=0)
    args = parser.parse_args()
    manifest = write_workload(
        args.output_dir,
        initial_pages=args.initial_pages,
        steps=args.steps,
        update_mode=args.update_mode,
        access_pattern=args.access_pattern,
        seed=args.seed,
        patch_every=args.patch_every,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
