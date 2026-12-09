"""E3: ablation of eviction policy, prefetch, copy mode and storage backend."""

import argparse
import json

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

CONFIGS = [
    # The inline capture is the safe default; the deferred KV copy is opt-in
    # here so this ablation still measures it, but it is experimental.
    {"name": "cost_async_prefetch", "env": {"MEMT_KV_SYNC": "0"}, "backend": "file"},
    {
        "name": "lru",
        "env": {"MEMT_EVICTION_POLICY": "lru", "MEMT_KV_SYNC": "0"},
        "backend": "file",
    },
    {
        "name": "no_prefetch",
        "env": {"MEMT_PREFETCH_SESSIONS": "0", "MEMT_KV_SYNC": "0"},
        "backend": "file",
    },
    {"name": "sync_kv", "env": {"MEMT_KV_SYNC": "1"}, "backend": "file"},
    {"name": "memt_stack.matrix_memory", "env": {"MEMT_KV_SYNC": "0"}, "backend": "memt_stack.matrix_memory"},
]


def _timing(metrics, name, key="p99_ms"):
    return (metrics.get("timings") or {}).get(name, {}).get(key, 0.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--base", type=int, default=128)
    parser.add_argument("--append", type=int, default=48)
    parser.add_argument("--think-ms", type=int, default=10)
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    results = {"config": vars(args), "arms": []}
    table = []
    specs = synthetic_sessions(
        args.sessions,
        steps=args.steps,
        base_tokens=args.base,
        append_tokens=args.append,
        think_ms=args.think_ms,
        seed=71,
    )
    for index, config in enumerate(CONFIGS):
        server = Server(
            model=args.model,
            port=args.port,
            capacity=args.capacity,
            backend=config["backend"],
            env={
                **config["env"],
                "MEMT_SNAPSHOT_RETENTION": "0",
            },
            extra_args=["--random-seed", "42"],
            log_name=f"{config['name']}.log",
        )
        try:
            server.start()
            client = Client(server.port)
            warmup(server.port)
            client.metrics(reset=True)
            run_specs = [{**spec, "id": f"{config['name']}-{spec['id']}"} for spec in specs]
            records, elapsed = run_replay(server.port, run_specs, retain_kv=True)
            metrics = client.metrics_aggregate()
            ok = [record for record in records if record["status"] == 200]
            latencies = [record["latency_ms"] for record in ok]
            creates = [record["create_ms"] for record in records if record.get("create_ms")]
            arm = {
                "name": config["name"],
                **summarize(latencies),
                **summarize(creates, prefix="create"),
                "requests": len(records),
                "ok": len(ok),
                "restored": sum(1 for record in records if record["restored"]),
                "restored_kv": sum(1 for record in records if record["restored_kv"]),
                "evictions": int(metrics.get("counters", {}).get("evict.idle", 0) or 0),
                "evict_p99_ms": _timing(metrics, "evict.total_ms"),
                "capture_p99_ms": _timing(metrics, "kv.capture_ms"),
                "write_p99_ms": _timing(metrics, "kv.write_ms"),
                "writer_job_p99_ms": _timing(metrics, "writer.job_ms"),
                "restore_kv_p99_ms": _timing(metrics, "restore.kv_ms"),
                "metrics": metrics,
            }
            results["arms"].append({**arm, "config": config})
            table.append(
                {
                    "ablation": arm["name"],
                    "p50": round(arm.get("latency_p50_ms", 0), 1),
                    "p95": round(arm.get("latency_p95_ms", 0), 1),
                    "p99": round(arm.get("latency_p99_ms", 0), 1),
                    "create_p99": round(arm.get("create_p99_ms", 0), 1),
                    "evict_p99": round(arm["evict_p99_ms"], 1),
                    "restore_p99": round(arm["restore_kv_p99_ms"], 1),
                    "evictions": arm["evictions"],
                    "restored_kv": arm["restored_kv"],
                }
            )
        finally:
            server.stop()
            if not args.keep:
                server.cleanup()
        print(f"[{index + 1}/{len(CONFIGS)}] {config['name']}: {json.dumps(table[-1])}")
    print_table(
        table,
        ["ablation", "p50", "p95", "p99", "create_p99", "evict_p99", "restore_p99", "evictions", "restored_kv"],
    )
    path = write_result("e3-ablation", results)
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
