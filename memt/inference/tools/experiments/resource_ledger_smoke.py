"""Deterministic CPU/CUDA smoke runner for the matrix-memory resource ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger


def run_smoke(output_dir: str | Path, *, device: str = "cpu", pool_bytes: int = 512):
    """Run a tiny create/prefetch/read/commit/abort workload and persist its ledger."""
    if type(pool_bytes) is not int or pool_bytes < 256:
        raise ValueError("pool_bytes must be an integer of at least 256")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    ledger = ResourceCostLedger(
        run_id=f"resource-ledger-smoke-{uuid4().hex}",
        workload_id="matrix-memory-ledger-smoke",
        context={"policy": "smoke", "scheduler": "fifo"},
    )
    descriptor = MatrixDescriptor(
        "float32",
        (4, 4),
        (2, 2),
        LayoutDescriptor("c", (0, 1), 0),
    )
    source = np.arange(16, dtype=np.float32).reshape(4, 4)

    with Runtime.open(
        device=device,
        budget=ResourceBudget(device_bytes=pool_bytes),
        resource_ledger=ledger,
    ) as runtime:
        handle = runtime.create_matrix(descriptor, source)
        runtime.sample_resource_usage()

        handle.prefetch_device_page((0, 0))
        np.testing.assert_array_equal(
            handle.read_device_page((0, 0)),
            source[:2, :2],
        )

        with handle.begin_transaction() as transaction:
            transaction.overwrite(source + 1)
            result = transaction.commit()
            if not result.committed:
                raise RuntimeError("smoke update did not publish")

        with handle.begin_transaction() as transaction:
            transaction.overwrite(source + 2)
            transaction.rollback()

        np.testing.assert_array_equal(handle.read(), source + 1)
        runtime.sample_resource_usage()

        ledger_errors = {
            "runtime": runtime.resource_ledger_errors,
            "device_pool": runtime.device_pool.resource_ledger_errors,
            "host_store": runtime.host_store._resource_ledger_errors,
            "page_store": runtime.page_store._resource_ledger_errors,
            "disk_store": runtime.disk_store._resource_ledger_errors,
        }
        actual_device = runtime.device_pool.device

    events = ledger.events()
    event_types = {event.event_type for event in events}
    required_event_types = {
        "allocate",
        "release",
        "h2d",
        "d2h",
        "ssd_read",
        "ssd_write",
        "commit",
        "abort",
        "sample",
    }
    missing_event_types = sorted(required_event_types - event_types)
    summary = ledger.summary()
    accounting_ok = (
        summary["live_allocation_count"] == 0
        and summary["current_bytes_by_tier"]["hbm"] == 0
        and summary["current_bytes_by_tier"]["host"] == 0
        and summary["occupancy_byte_ns"]["hbm"] > 0
        and all(count >= 2 for count in summary["sample_count_by_tier"].values())
    )
    ledger_ok = not any(ledger_errors.values())
    passed = not missing_event_types and accounting_ok and ledger_ok

    events_path = output / "resource_events.jsonl"
    summary_path = output / "resource_summary.json"
    ledger.write_jsonl(events_path)
    report = {
        "passed": passed,
        "run_id": ledger.run_id,
        "workload_id": "matrix-memory-ledger-smoke",
        "device": actual_device,
        "pool_bytes": pool_bytes,
        "event_count": len(events),
        "missing_event_types": missing_event_types,
        "ledger_errors": ledger_errors,
        "accounting_ok": accounting_ok,
        "summary": summary,
        "events_path": str(events_path),
        "summary_path": str(summary_path),
    }
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if not passed:
        raise RuntimeError(
            "resource ledger smoke failed: "
            f"missing_events={missing_event_types}, "
            f"accounting_ok={accounting_ok}, ledger_errors={ledger_errors}"
        )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--pool-bytes", type=int, default=512)
    args = parser.parse_args(argv)
    report = run_smoke(
        args.output_dir,
        device=args.device,
        pool_bytes=args.pool_bytes,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
