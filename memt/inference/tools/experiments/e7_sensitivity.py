"""E7: sensitivity to working-set size, think time and append length."""

import argparse
import itertools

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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--loads", default="4,8,16")
    parser.add_argument("--think-ms", default="0,50,200")
    parser.add_argument("--appends", default="16,128,512")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--base", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument("--slo-ms", type=float, default=500.0)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    loads = [int(value) for value in args.loads.split(",")]
    thinks = [int(value) for value in args.think_ms.split(",")]
    appends = [int(value) for value in args.appends.split(",")]
    results = {"config": vars(args), "runs": []}
    server = Server(
        model=args.model,
        port=args.port,
        capacity=args.capacity,
        env={"MEMT_PREFETCH_SESSIONS": "2", "MEMT_SNAPSHOT_RETENTION": "0"},
        extra_args=["--random-seed", "42"],
    )
    try:
        server.start()
        client = Client(server.port)
        warmup(server.port)
        for load, think, append in itertools.product(loads, thinks, appends):
            specs = synthetic_sessions(
                load,
                steps=args.steps,
                base_tokens=args.base,
                append_tokens=append,
                think_ms=think,
                seed=17,
            )
            prefix = f"e7-{load}-{think}-{append}"
            run_specs = [{**spec, "id": f"{prefix}-{spec['id']}"} for spec in specs]
            client.metrics(reset=True)
            records, elapsed = run_replay(server.port, run_specs, retain_kv=True)
            metrics = client.metrics_aggregate()
            ok = [record for record in records if record["status"] == 200]
            latencies = [record["latency_ms"] for record in ok]
            good = sum(1 for value in latencies if value <= args.slo_ms)
            run = {
                "load": load,
                "think_ms": think,
                "append": append,
                **summarize(latencies),
                "requests": len(records),
                "ok": len(ok),
                "goodput": good / elapsed if elapsed else 0.0,
                "restored_kv": sum(1 for record in records if record["restored_kv"]),
                "evictions": int(metrics.get("counters", {}).get("evict.idle", 0) or 0),
            }
            results["runs"].append(run)
        print(
            "runs:", len(results["runs"]),
            "success:", sum(1 for run in results["runs"] if run["ok"] == run["requests"]),
        )
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()

    rows = []
    for run in sorted(results["runs"], key=lambda item: item.get("latency_p99_ms", 0), reverse=True)[:12]:
        rows.append(
            {
                "load": run["load"],
                "think": run["think_ms"],
                "append": run["append"],
                "p50": round(run.get("latency_p50_ms", 0), 1),
                "p95": round(run.get("latency_p95_ms", 0), 1),
                "p99": round(run.get("latency_p99_ms", 0), 1),
                "ok": f"{run['ok']}/{run['requests']}",
                "goodput": round(run["goodput"], 2),
                "restored_kv": run["restored_kv"],
                "evictions": run["evictions"],
            }
        )
    print_table(rows, ["load", "think", "append", "p50", "p95", "p99", "ok", "goodput", "restored_kv", "evictions"])
    path = write_result("e7-sensitivity", results)
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
