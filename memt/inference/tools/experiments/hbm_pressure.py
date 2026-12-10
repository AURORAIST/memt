"""Sweep a fixed DevicePool budget under increasing matrix working-set pressure.

This runner delegates every measured point to the real matrix-memory Runtime,
DevicePool and PageResidencyManager through baseline_runner. CPU mode is a
correctness/allocator smoke; CUDA mode is the hardware performance path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from tools.experiments.baseline_runner import run_baseline_suite


def _parse_ratios(value: str) -> tuple[float, ...]:
    try:
        ratios = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ratios must be comma-separated numbers") from exc
    if not ratios or any(not math.isfinite(item) or item <= 0 for item in ratios):
        raise argparse.ArgumentTypeError("ratios must be finite positive numbers")
    if len(set(ratios)) != len(ratios):
        raise argparse.ArgumentTypeError("ratios must not contain duplicates")
    return ratios


def run_hbm_pressure_sweep(
    output_dir: str | Path,
    *,
    pool_bytes: int,
    page_side: int = 8,
    ratios: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0),
    rounds: int = 3,
    seed: int = 7,
    device: str = "cpu",
    host_bytes: int = 64 << 20,
    ssd_bytes: int = 16 << 30,
) -> dict[str, Any]:
    """Run a fixed-HBM sweep and persist point-level plus aggregate reports."""
    for name, value in (
        ("pool_bytes", pool_bytes),
        ("page_side", page_side),
        ("rounds", rounds),
        ("host_bytes", host_bytes),
        ("ssd_bytes", ssd_bytes),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if device not in ("cpu", "cuda", "cuda:0"):
        raise ValueError("device must be cpu, cuda or cuda:0")
    if not ratios or any(
        not math.isfinite(ratio) or ratio <= 0 for ratio in ratios
    ):
        raise ValueError("ratios must be finite positive numbers")
    if len(set(ratios)) != len(ratios):
        raise ValueError("ratios must not contain duplicates")

    page_bytes = page_side * page_side * 4
    if pool_bytes < page_bytes:
        raise ValueError("pool_bytes must be large enough for at least one page")
    if device.startswith("cuda") and page_bytes % 256:
        raise ValueError("CUDA page payload bytes must be a multiple of 256")

    pool_pages = pool_bytes // page_bytes
    effective_pool_bytes = pool_pages * page_bytes
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    points: list[dict[str, Any]] = []
    environment: dict[str, Any] | None = None
    git_sha: str | None = None

    for requested_ratio in ratios:
        working_pages = max(1, math.ceil(pool_pages * requested_ratio))
        achieved_ratio = working_pages / pool_pages
        point_name = f"working-set-{working_pages}-pages"
        point_dir = output / point_name
        suite = run_baseline_suite(
            point_dir,
            tenants=1,
            pages_per_object=working_pages,
            page_side=page_side,
            pool_bytes=effective_pool_bytes,
            host_bytes=host_bytes,
            ssd_bytes=ssd_bytes,
            rounds=rounds,
            seed=seed,
            device=device,
            arms=("gmmr-managed",),
        )
        arm = suite["arms"]["gmmr-managed"]
        if environment is None:
            environment = suite.get("environment")
            git_sha = suite.get("git_sha")
        residency = arm.get("device_residency_before_close", {})
        runtime_metrics = arm.get("runtime_metrics_before_close", {})
        access_seconds = float(arm.get("access_wall_seconds", 0.0))
        access_count = int(arm.get("access_count", 0))
        cost = arm.get("cost_report", {})
        transfer_bytes = cost.get("transfer_bytes", {})
        cache_hits = residency.get("cache_hit_count")
        cache_misses = residency.get("cache_miss_count")
        peak_resident = residency.get("peak_resident_bytes")
        point = {
            "requested_working_set_to_hbm_ratio": requested_ratio,
            "achieved_working_set_to_hbm_ratio": achieved_ratio,
            "working_set_pages": working_pages,
            "working_set_bytes": working_pages * page_bytes,
            "hbm_pool_bytes": effective_pool_bytes,
            "hbm_pool_pages": pool_pages,
            "device": device,
            "status": arm["status"],
            "measurement_kind": arm.get("measurement_kind"),
            "backend": arm.get("backend"),
            "access_count": access_count,
            "correct_accesses": int(arm.get("correct_accesses", 0)),
            "access_wall_seconds": access_seconds,
            "accesses_per_second": (
                access_count / access_seconds if access_seconds > 0 else None
            ),
            "access_latency_ns": arm.get("access_latency_ns", {}),
            "resident_bytes_at_end": residency.get("resident_bytes"),
            "peak_resident_bytes": peak_resident,
            "peak_hbm_utilization": (
                peak_resident / effective_pool_bytes
                if peak_resident is not None else None
            ),
            "resident_pages_at_end": residency.get("resident_pages"),
            "cache_hit_count": cache_hits,
            "cache_miss_count": cache_misses,
            "cache_hit_rate": (
                cache_hits / (cache_hits + cache_misses)
                if cache_hits is not None and cache_misses is not None
                and cache_hits + cache_misses > 0 else None
            ),
            "eviction_count": residency.get("eviction_count"),
            "upload_count": residency.get("upload_count"),
            "upload_bytes": residency.get("upload_bytes"),
            "readback_bytes": residency.get("readback_bytes"),
            "transfer_bytes_by_tier": {
                "h2d": transfer_bytes.get("h2d", 0),
                "d2h": transfer_bytes.get("d2h", 0),
                "host_copy": transfer_bytes.get("host_copy", 0),
                "ssd_read": transfer_bytes.get("ssd_read", 0),
                "ssd_write": transfer_bytes.get("ssd_write", 0),
            },
            "sampled_peak_host_bytes": cost.get(
                "sampled_peak_bytes_by_tier", {}
            ).get("host"),
            "sampled_peak_ssd_bytes": cost.get(
                "sampled_peak_bytes_by_tier", {}
            ).get("ssd"),
            "hbm_occupancy_byte_seconds": cost.get(
                "occupancy_byte_seconds", {}
            ).get("hbm"),
            "sampled_host_occupancy_byte_seconds": cost.get(
                "sampled_occupancy_byte_seconds", {}
            ).get("host"),
            "sampled_ssd_occupancy_byte_seconds": cost.get(
                "sampled_occupancy_byte_seconds", {}
            ).get("ssd"),
            "device_pool_peak_allocated_bytes": runtime_metrics.get(
                "device.peak_allocated_bytes"
            ),
            "accounting_ok": arm.get("accounting_ok"),
            "point_summary": str(point_dir / "baseline_summary.json"),
            "cost_report": str(point_dir / "gmmr-managed" / "cost_report.json"),
            "resource_events": str(
                point_dir / "gmmr-managed" / "resource_events.jsonl"
            ),
            "error": arm.get("error"),
        }
        points.append(point)

    failures = [
        point for point in points
        if point["status"] != "passed"
        or point["correct_accesses"] != point["access_count"]
        or point["accounting_ok"] is not True
    ]
    payload = {
        "schema_version": 1,
        "status": "failed" if failures else "completed",
        "experiment": "fixed_hbm_working_set_pressure",
        "device": device,
        "environment": environment,
        "git_sha": git_sha,
        "measurement_kind": (
            "cuda_device_residency_measurement"
            if device.startswith("cuda")
            else "cpu_bytearray_correctness_smoke"
        ),
        "timing_interpretation": (
            "CUDA host-wall access latency includes device page prefetch and "
            "synchronized readback; use the CUDA Timeline report for kernel and "
            "memcpy execution intervals."
            if device.startswith("cuda")
            else "CPU BytearrayDeviceBackend timing is not GPU performance evidence."
        ),
        "configuration": {
            "pool_bytes_requested": pool_bytes,
            "pool_bytes_effective": effective_pool_bytes,
            "page_side": page_side,
            "page_bytes": page_bytes,
            "pool_pages": pool_pages,
            "ratios": list(ratios),
            "rounds": rounds,
            "seed": seed,
            "host_bytes": host_bytes,
            "ssd_bytes": ssd_bytes,
        },
        "points": points,
        "failed_points": len(failures),
    }
    summary_path = output / "hbm_pressure_summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    csv_path = output / "hbm_pressure_summary.csv"
    columns = [
        "requested_working_set_to_hbm_ratio",
        "achieved_working_set_to_hbm_ratio",
        "working_set_pages",
        "working_set_bytes",
        "hbm_pool_bytes",
        "status",
        "access_count",
        "correct_accesses",
        "access_wall_seconds",
        "accesses_per_second",
        "peak_resident_bytes",
        "peak_hbm_utilization",
        "cache_hit_count",
        "cache_hit_rate",
        "cache_miss_count",
        "eviction_count",
        "upload_bytes",
        "readback_bytes",
        "transfer_bytes_by_tier",
        "sampled_peak_host_bytes",
        "sampled_peak_ssd_bytes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for point in points:
            writer.writerow({key: point.get(key) for key in columns})
    payload["summary_json"] = str(summary_path)
    payload["summary_csv"] = str(csv_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-bytes", type=int, default=1 << 20)
    parser.add_argument("--page-side", type=int, default=8)
    parser.add_argument("--ratios", type=_parse_ratios, default=(0.5, 1, 2, 4, 8))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), default="cpu")
    parser.add_argument("--host-bytes", type=int, default=64 << 20)
    parser.add_argument("--ssd-bytes", type=int, default=16 << 30)
    args = parser.parse_args(argv)
    report = run_hbm_pressure_sweep(
        args.output_dir,
        pool_bytes=args.pool_bytes,
        page_side=args.page_side,
        ratios=args.ratios,
        rounds=args.rounds,
        seed=args.seed,
        device=args.device,
        host_bytes=args.host_bytes,
        ssd_bytes=args.ssd_bytes,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
