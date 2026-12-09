"""E1: capacity elasticity under a multi-session working set.

Each run replays N synthetic agent sessions against a rank that can host only
``capacity`` of them. ``full`` keeps memory and KV, ``memory`` keeps only the
model-internal memory, and ``resident`` is the no-eviction upper bound.
"""

import argparse

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    print_table,
    summarize,
    warmup,
    write_result,
)
from .replay import run_replay
from .workloads import synthetic_sessions


def load_specs(count, steps, base, append, think_ms, prefix):
    specs = synthetic_sessions(
        count, steps=steps, base_tokens=base, append_tokens=append, think_ms=think_ms
    )
    return [{**spec, "id": f"{prefix}-{spec['id']}"} for spec in specs]


def run_arm(port, specs, *, retain_kv, slo_ms, commit_memory=False):
    client = Client(port)
    client.metrics(reset=True)
    records, elapsed = run_replay(
        port, specs, retain_kv=retain_kv, commit_memory=commit_memory
    )
    metrics = client.metrics_aggregate()
    ok = [record for record in records if record["status"] == 200]
    latencies = [record["latency_ms"] for record in ok]
    good = sum(1 for value in latencies if value <= slo_ms)
    summary = {
        **summarize(latencies),
        "requests": len(records),
        "ok": len(ok),
        "success_rate": len(ok) / len(records) if records else 0.0,
        "status": {str(status): sum(1 for r in records if r["status"] == status) for status in sorted({r["status"] for r in records})},
        "goodput": good / elapsed if elapsed else 0.0,
        "turns_per_s": len(records) / elapsed if elapsed else 0.0,
        "restored": sum(1 for record in records if record["restored"]),
        "restored_kv": sum(1 for record in records if record["restored_kv"]),
        "create_evictions": int(metrics.get("counters", {}).get("evict.idle", 0) or 0),
        "metrics": metrics,
    }
    return summary, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--loads", default="8,16,32")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--base", type=int, default=128)
    parser.add_argument("--append", type=int, default=48)
    parser.add_argument("--think-ms", type=int, default=10)
    parser.add_argument("--slo-ms", type=float, default=500.0)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    loads = [int(value) for value in args.loads.split(",")]

    results = {"config": vars(args), "arms": []}
    server = Server(
        model=args.model,
        port=args.port,
        state_dir=args.state_dir,
        capacity=args.capacity,
        extra_args=["--random-seed", "42"],
    )
    try:
        server.start()
        warmup(server.port)
        for arm, retain_kv, commit_memory in (
            ("full", True, False),
            ("memory", False, False),
            ("native", False, True),
        ):
            for load in loads:
                specs = load_specs(
                    load, args.steps, args.base, args.append, args.think_ms, f"{arm}{load}"
                )
                summary, records = run_arm(
                    server.port,
                    specs,
                    retain_kv=retain_kv,
                    slo_ms=args.slo_ms,
                    commit_memory=commit_memory,
                )
                results["arms"].append(
                    {"arm": arm, "load": load, "capacity": args.capacity, **summary}
                )
                results["arms"][-1]["records"] = records
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()

    resident_capacity = sum(loads) + 2
    resident = Server(
        model=args.model,
        state_dir=(server.state_dir.parent / f"{server.state_dir.name}-resident")
        if args.state_dir is None
        else None,
        capacity=resident_capacity,
        extra_args=["--random-seed", "42"],
    )
    try:
        resident.start()
        warmup(resident.port)
        for load in loads:
            specs = load_specs(
                load, args.steps, args.base, args.append, args.think_ms, f"res{load}"
            )
            summary, records = run_arm(
                resident.port, specs, retain_kv=True, slo_ms=args.slo_ms
            )
            results["arms"].append(
                {"arm": "resident", "load": load, "capacity": resident_capacity, **summary}
            )
            results["arms"][-1]["records"] = records
    finally:
        resident.stop()
        if not args.keep:
            resident.cleanup()

    rows = []
    for arm in results["arms"]:
        rows.append(
            {
                "arm": arm["arm"],
                "load": arm["load"],
                "cap": arm["capacity"],
                "p50": round(arm.get("latency_p50_ms", 0), 1),
                "p95": round(arm.get("latency_p95_ms", 0), 1),
                "p99": round(arm.get("latency_p99_ms", 0), 1),
                "ok": f"{arm['ok']}/{arm['requests']}",
                "restored_kv": arm["restored_kv"],
                "evicted": arm["create_evictions"],
                "turns/s": round(arm["turns_per_s"], 2),
            }
        )
    print_table(rows, ["arm", "load", "cap", "p50", "p95", "p99", "ok", "restored_kv", "evicted", "turns/s"])
    path = write_result("e1-capacity", results)
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
