"""Summarize CUDA kernel, memcpy and API activity from an Nsight Systems SQLite export.

Export an .nsys-rep first with:
  nsys export --type sqlite --output trace.sqlite trace.nsys-rep

All exported timestamps are treated as nanoseconds. This tool reports observed
GPU activity only; it never substitutes host enqueue time for kernel execution.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any


_KERNEL_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
)
_MEMCPY_TABLES = (
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMCPY2",
)
_API_TABLES = (
    "CUPTI_ACTIVITY_KIND_RUNTIME",
    "CUPTI_ACTIVITY_KIND_DRIVER",
)


def _tables(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')
    }


def _strings(connection: sqlite3.Connection, tables: set[str]) -> dict[int, str]:
    if "StringIds" not in tables:
        return {}
    columns = _columns(connection, "StringIds")
    if not {"id", "value"}.issubset(columns):
        return {}
    return {
        int(row[0]): str(row[1])
        for row in connection.execute('SELECT id, value FROM "StringIds"')
    }


def _duration(row: sqlite3.Row, columns: set[str]) -> tuple[int, int, int] | None:
    if "start" not in columns:
        return None
    start = int(row["start"])
    if "end" in columns and row["end"] is not None:
        end = int(row["end"])
    elif "duration" in columns and row["duration"] is not None:
        end = start + int(row["duration"])
    else:
        return None
    if start < 0 or end < start:
        return None
    return start, end, end - start


def _union_duration(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    merged = 0
    start, end = sorted(intervals)[0]
    for next_start, next_end in sorted(intervals)[1:]:
        if next_start > end:
            merged += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return merged + end - start


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def _read_activity(
    connection: sqlite3.Connection,
    table: str,
    string_ids: dict[int, str],
) -> list[dict[str, Any]]:
    columns = _columns(connection, table)
    if "start" not in columns or not ({"end", "duration"} & columns):
        return []
    rows = connection.execute(f'SELECT * FROM "{table}"')
    activities = []
    for row in rows:
        interval = _duration(row, columns)
        if interval is None:
            continue
        start, end, duration = interval
        name = None
        if "demangledName" in columns and row["demangledName"]:
            name = str(row["demangledName"])
        elif "name" in columns and row["name"]:
            name = str(row["name"])
        elif "nameId" in columns and row["nameId"] is not None:
            name = string_ids.get(int(row["nameId"]), f"nameId:{row['nameId']}")
        item = {
            "start_ns": start,
            "end_ns": end,
            "duration_ns": duration,
            "name": name or table,
        }
        for column in ("deviceId", "contextId", "streamId", "correlationId", "bytes", "copyKind"):
            if column in columns and row[column] is not None:
                item[column] = int(row[column])
        activities.append(item)
    return activities


def analyze_nsys_sqlite(
    database_path: str | Path,
    *,
    replay_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Analyze an Nsight Systems SQLite export using schema introspection."""
    database = Path(database_path)
    if not database.is_file():
        raise FileNotFoundError(database)
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        available = _tables(connection)
        strings = _strings(connection, available)

        kernel_rows = [
            activity
            for table in _KERNEL_TABLES if table in available
            for activity in _read_activity(connection, table, strings)
        ]
        memcpy_rows = [
            activity
            for table in _MEMCPY_TABLES if table in available
            for activity in _read_activity(connection, table, strings)
        ]
        api_by_table = {
            table: _read_activity(connection, table, strings)
            for table in _API_TABLES if table in available
        }
        nvtx_rows = []
        if "NVTX_EVENTS" in available:
            nvtx_columns = _columns(connection, "NVTX_EVENTS")
            if "start" in nvtx_columns and ({"end", "duration"} & nvtx_columns):
                for row in connection.execute('SELECT * FROM "NVTX_EVENTS"'):
                    interval = _duration(row, nvtx_columns)
                    if interval is None:
                        continue
                    start, end, duration = interval
                    label = None
                    if "text" in nvtx_columns and row["text"]:
                        label = str(row["text"])
                    elif "textId" in nvtx_columns and row["textId"] is not None:
                        label = strings.get(int(row["textId"]), f"textId:{row['textId']}")
                    nvtx_rows.append({
                        "start_ns": start,
                        "end_ns": end,
                        "duration_ns": duration,
                        "label": label or "unnamed",
                    })

    if not kernel_rows and not memcpy_rows:
        raise ValueError(
            "No CUDA kernel or memcpy activity found. Export an Nsight Systems "
            "SQLite trace containing CUDA activities."
        )

    kernel_durations = [row["duration_ns"] for row in kernel_rows]
    kernel_intervals = [
        (row["start_ns"], row["end_ns"])
        for row in kernel_rows if row["duration_ns"] > 0
    ]
    memcpy_durations = [row["duration_ns"] for row in memcpy_rows]
    memcpy_intervals = [
        (row["start_ns"], row["end_ns"])
        for row in memcpy_rows if row["duration_ns"] > 0
    ]
    activity_intervals = kernel_intervals + memcpy_intervals

    kernel_by_name: dict[str, list[int]] = defaultdict(list)
    device_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"kernels": [], "memcpys": []}
    )
    for row in kernel_rows:
        kernel_by_name[row["name"]].append(row["duration_ns"])
        device_rows[str(row.get("deviceId", "unknown"))]["kernels"].append(row)
    for row in memcpy_rows:
        device_rows[str(row.get("deviceId", "unknown"))]["memcpys"].append(row)

    per_device = {}
    per_device_busy_ns = 0
    for device_id, grouped in sorted(device_rows.items()):
        device_kernels = grouped["kernels"]
        device_memcpys = grouped["memcpys"]
        device_kernel_intervals = [
            (item["start_ns"], item["end_ns"])
            for item in device_kernels if item["duration_ns"] > 0
        ]
        device_memcpy_intervals = [
            (item["start_ns"], item["end_ns"])
            for item in device_memcpys if item["duration_ns"] > 0
        ]
        device_busy_ns = _union_duration(
            device_kernel_intervals + device_memcpy_intervals
        )
        per_device_busy_ns += device_busy_ns
        per_device[device_id] = {
            "kernel_count": len(device_kernels),
            "memcpy_count": len(device_memcpys),
            "kernel_duration_ns": sum(
                item["duration_ns"] for item in device_kernels
            ),
            "memcpy_duration_ns": sum(
                item["duration_ns"] for item in device_memcpys
            ),
            "memcpy_bytes": sum(int(item.get("bytes", 0)) for item in device_memcpys),
            "busy_union_ns": device_busy_ns,
        }

    memcpy_by_kind: dict[str, dict[str, int]] = {}
    for row in memcpy_rows:
        kind = str(row.get("copyKind", "unknown"))
        stats = memcpy_by_kind.setdefault(kind, {"count": 0, "bytes": 0, "duration_ns": 0})
        stats["count"] += 1
        stats["bytes"] += int(row.get("bytes", 0))
        stats["duration_ns"] += row["duration_ns"]

    nvtx_attribution = []
    for nvtx in nvtx_rows:
        if not nvtx["label"].startswith("u53:"):
            continue
        range_start = nvtx["start_ns"]
        range_end = nvtx["end_ns"]
        overlapping_kernels = [
            row for row in kernel_rows
            if row["start_ns"] < range_end and row["end_ns"] > range_start
        ]
        overlapping_memcpys = [
            row for row in memcpy_rows
            if row["start_ns"] < range_end and row["end_ns"] > range_start
        ]
        kernel_overlap_ns = sum(
            max(0, min(row["end_ns"], range_end) - max(row["start_ns"], range_start))
            for row in overlapping_kernels
        )
        memcpy_overlap_ns = sum(
            max(0, min(row["end_ns"], range_end) - max(row["start_ns"], range_start))
            for row in overlapping_memcpys
        )
        nvtx_attribution.append({
            "label": nvtx["label"],
            "range_duration_ns": nvtx["duration_ns"],
            "kernel_count": len(overlapping_kernels),
            "kernel_overlap_sum_ns": kernel_overlap_ns,
            "kernel_names": sorted({
                row["name"] for row in overlapping_kernels
            }),
            "memcpy_count": len(overlapping_memcpys),
            "memcpy_bytes": sum(
                int(row.get("bytes", 0)) for row in overlapping_memcpys
            ),
            "memcpy_overlap_sum_ns": memcpy_overlap_ns,
        })

    api_summary = {}
    for table, rows in api_by_table.items():
        by_name: dict[str, list[int]] = defaultdict(list)
        for row in rows:
            by_name[row["name"]].append(row["duration_ns"])
        api_summary[table] = {
            "call_count": len(rows),
            "total_duration_ns": sum(row["duration_ns"] for row in rows),
            "by_name": {
                name: {"count": len(values), "total_duration_ns": sum(values)}
                for name, values in sorted(by_name.items())
            },
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "measurement_kind": "nsys_cuda_timeline",
        "source_file": database.name,
        "available_activity_tables": sorted(
            table for table in available
            if table.startswith("CUPTI_ACTIVITY_KIND_")
        ),
        "kernel_activity": {
            "count": len(kernel_rows),
            "total_duration_ns": sum(kernel_durations),
            "busy_union_ns": _union_duration(kernel_intervals),
            "p50_duration_ns": _percentile(kernel_durations, 0.50),
            "p95_duration_ns": _percentile(kernel_durations, 0.95),
            "p99_duration_ns": _percentile(kernel_durations, 0.99),
            "top_kernels": [
                {"name": name, "count": len(values), "total_duration_ns": sum(values)}
                for name, values in sorted(
                    kernel_by_name.items(),
                    key=lambda item: (-sum(item[1]), item[0]),
                )[:25]
            ],
        },
        "memcpy_activity": {
            "count": len(memcpy_rows),
            "total_duration_ns": sum(memcpy_durations),
            "busy_union_ns": _union_duration(memcpy_intervals),
            "total_bytes": sum(int(row.get("bytes", 0)) for row in memcpy_rows),
            "by_copy_kind": memcpy_by_kind,
        },
        "gpu_activity": {
            "busy_union_ns": per_device_busy_ns,
            "wall_clock_union_ns": _union_duration(activity_intervals),
            "overlap_factor": (
                sum(kernel_durations) + sum(memcpy_durations)
            ) / max(1, per_device_busy_ns),
            "per_device": per_device,
        },
        "cuda_api_activity": api_summary,
        "nvtx_ranges": {
            "count": len(nvtx_rows),
            "u53_ranges": [
                item for item in nvtx_rows
                if item["label"].startswith("u53:")
            ],
            "u53_activity_attribution": nvtx_attribution,
        },
        "interpretation_notes": [
            "Kernel durations come from GPU activity records, not host launch API durations.",
            "GPU busy union is the union of observed kernel and memcpy intervals; overlapping activities are counted once.",
            "Memcpy copyKind values are preserved as raw Nsight enum values because enum labels vary by export version.",
            "NVTX attribution is interval overlap, not proof of exclusive causality; nested event and runtime ranges may include the same GPU activity.",
        ],
    }
    if replay_report_path is not None:
        replay_path = Path(replay_report_path)
        replay = json.loads(replay_path.read_text(encoding="utf-8"))
        report["replay_context"] = {
            "report_file": replay_path.name,
            "trace_sha256": replay.get("trace_sha256"),
            "operation_count": replay.get("operation_count"),
            "device": replay.get("device"),
            "latency_scopes": replay.get("latency_breakdown_ns"),
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--replay-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze_nsys_sqlite(
        args.sqlite,
        replay_report_path=args.replay_report,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
