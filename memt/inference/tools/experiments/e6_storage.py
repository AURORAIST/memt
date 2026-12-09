"""E6: per-session storage — constant memory state versus linear KV growth."""

import argparse
import statistics
import time

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    create_with_retry,
    print_table,
    write_result,
)
from .workloads import token_ids


def _durable_size(path, *, deadline=1.0):
    """File size after the deferred KV writer has landed, or 0 if absent."""
    expiry = time.monotonic() + deadline
    while True:
        if path.is_file():
            return path.stat().st_size
        if time.monotonic() >= expiry:
            return 0
        time.sleep(0.01)


def measure(client, server, length, session):
    prompt = token_ids(length, 6000 + length)
    status, body = create_with_retry(client, session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    status, lease_body = client.acquire(session, ttl=300)
    if status != 200:
        raise RuntimeError(f"acquire {session}: {status} {lease_body}")
    lease = lease_body["lease"]
    status, body = client.generate(session, prompt, lease=lease, max_new_tokens=4)
    client.release(session, lease)
    if status != 200:
        raise RuntimeError(f"generate {session}: {status} {body}")
    status, evicted = client.evict(session)
    if status != 200:
        raise RuntimeError(f"evict {session}: {status} {evicted}")
    memory = server.state_dir / f"{session}.safetensors"
    kv = server.state_dir / "kv" / "rank-0" / f"{session}.kv"
    tokens = (body.get("memt_kv") or {}).get("cached_tokens") or 0
    return {
        "mode": "kv_prefix",
        "length": length,
        "committed_tokens": tokens,
        "memory_bytes": _durable_size(memory),
        "kv_bytes": _durable_size(kv),
    }


def measure_native(client, server, length, session):
    """Commit the turn into memory, then shrink storage to the memory state."""
    prompt = token_ids(length, 7000 + length)
    status, body = create_with_retry(client, session, retain_kv=False)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    result = client.chat_turn(session, prompt, max_new_tokens=4, commit=True)
    if result["status"] != 200 or result["commit_status"] not in (None, 200):
        raise RuntimeError(f"turn {session}: {result}")
    status, evicted = client.evict(session)
    if status != 200:
        raise RuntimeError(f"evict {session}: {status} {evicted}")
    memory = server.state_dir / f"{session}.safetensors"
    kv = server.state_dir / "kv" / "rank-0" / f"{session}.kv"
    return {
        "mode": "memory_native",
        "length": length,
        "committed_tokens": length + len(result["body"].get("output_ids") or []),
        "memory_bytes": memory.stat().st_size if memory.is_file() else 0,
        "kv_bytes": kv.stat().st_size if kv.is_file() else 0,
    }


def _slope(rows):
    xs = [row["committed_tokens"] for row in rows]
    ys = [row["kv_bytes"] for row in rows]
    if len(xs) < 2:
        return 0.0
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    return numerator / denominator if denominator else 0.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=DEFAULT_MODEL)
    parser.add_argument("--lengths", default="256,512,1024,2048,4096,8192")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    lengths = [int(value) for value in args.lengths.split(",")]
    models = args.models.split(",")
    results = {"config": vars(args), "series": {}}
    table = []
    for model in models:
        server = Server(
            model=model,
            port=args.port,
            state_dir=args.state_dir if args.state_dir and len(models) == 1 else None,
            capacity=2,
            env={"MEMT_PREFETCH_SESSIONS": "0", "MEMT_SNAPSHOT_RETENTION": "0"},
            extra_args=["--random-seed", "42"],
        )
        try:
            server.start()
            client = Client(server.port)
            rows = []
            for index, length in enumerate(lengths):
                row = measure(client, server, length, f"e6-{index}-{length}")
                rows.append(row)
                native = measure_native(
                    client, server, length, f"e6n-{index}-{length}"
                )
                native["reference_kv_bytes"] = row["kv_bytes"]
                rows.append(native)
                for item in (row, native):
                    ratio_source = item.get("reference_kv_bytes") or item["kv_bytes"]
                    table.append(
                        {
                            "model": model.rsplit("/", 1)[-1],
                            "mode": item["mode"],
                            "len": length,
                            "tokens": item["committed_tokens"],
                            "memory_KB": round(item["memory_bytes"] / 1e3, 1),
                            "kv_MB": round(item["kv_bytes"] / 1e6, 2),
                            "ratio_kv/mem": round(ratio_source / item["memory_bytes"], 0)
                            if item["memory_bytes"]
                            else 0,
                        }
                    )
            slope = _slope([row for row in rows if row["mode"] == "kv_prefix"])
            mean_memory = statistics.fmean(row["memory_bytes"] for row in rows)
            results["series"][model] = {
                "rows": rows,
                "kv_bytes_per_token": slope,
                "mean_memory_bytes": mean_memory,
            }
            print(
                f"{model.rsplit('/', 1)[-1]}: {slope:.1f} KV bytes/token, "
                f"memory state {mean_memory / 1e3:.1f} KB"
            )
        finally:
            server.stop()
            if not args.keep:
                server.cleanup()
    print_table(table, ["model", "mode", "len", "tokens", "memory_KB", "kv_MB", "ratio_kv/mem"])
    path = write_result("e6-storage", results)
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
