"""E2: restoring memory+KV versus re-prefilling the same history.

For each history length we compare four paths on the next turn: resident
(continuation), restore memory+KV from disk, restore memory+KV from host
staging, restore memory only, and a fresh re-prefill of the whole history.
The measured crossover is the point where the KV restore becomes cheaper.
"""

import argparse

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    create_with_retry,
    print_table,
    write_result,
)
from .workloads import token_ids


def _turn(client, session, tokens, max_new_tokens=4):
    import time

    status, lease_body = client.acquire(session, ttl=300)
    if status != 200:
        raise RuntimeError(f"acquire {session}: {status} {lease_body}")
    lease = lease_body["lease"]
    started = time.perf_counter()
    status, body = client.generate(
        session, tokens, lease=lease, max_new_tokens=max_new_tokens
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    client.release(session, lease)
    if status != 200:
        raise RuntimeError(f"generate {session}: {status} {body}")
    return elapsed, body


def _sizes(server, session, *, deadline=1.0):
    """Durable sizes; retry briefly because the KV write is deferred by default."""
    import time

    memory = server.state_dir / f"{session}.safetensors"
    kv = server.state_dir / "kv" / "rank-0" / f"{session}.kv"
    expiry = time.monotonic() + deadline
    while True:
        sizes = (
            memory.stat().st_size if memory.is_file() else 0,
            kv.stat().st_size if kv.is_file() else 0,
        )
        if (sizes[0] and sizes[1]) or time.monotonic() >= expiry:
            return sizes
        time.sleep(0.01)


def measure_length(client, server, length, mode, index):
    prompt = token_ids(length, 9000 + length)
    suffix = [11, 12]
    row = {"mode": mode, "length": length}

    session = f"e2-{mode}-{length}-{index}"
    status, body = create_with_retry(client, session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    _, first = _turn(client, session, prompt)
    output = list(first.get("output_ids") or [])
    history = prompt + output
    client.evict(session)
    status, body = create_with_retry(client, session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"restore {session}: {status} {body}")
    turn_ms, second = _turn(client, session, history + suffix)
    # Read the durable sizes after the restored turn: the writer thread is
    # allowed to finish the KV safetensors write and fsync off the create path.
    memory_bytes, kv_bytes = _sizes(server, session)
    meta = second.get("meta_info") or {}
    row.update(
        {
            "arm": "kv",
            "memory_bytes": memory_bytes,
            "kv_bytes": kv_bytes,
            "restored": body.get("restored"),
            "restored_kv": body.get("restored_kv"),
            "second_turn_ms": turn_ms,
            "cached_tokens": meta.get("cached_tokens"),
            "kv_cached_tokens": (second.get("memt_kv") or {}).get("cached_tokens"),
            "prompt_tokens": meta.get("prompt_tokens"),
        }
    )
    names = {f"e2-{mode}-{length}-{index}": row}

    memory_session = f"e2m-{mode}-{length}-{index}"
    status, body = create_with_retry(client, memory_session, retain_kv=False)
    if status != 200:
        raise RuntimeError(f"create {memory_session}: {status} {body}")
    _, first = _turn(client, memory_session, prompt)
    output = list(first.get("output_ids") or [])
    client.evict(memory_session)
    status, body = create_with_retry(client, memory_session, retain_kv=False)
    memory_turn_ms, second = _turn(client, memory_session, suffix)
    meta = second.get("meta_info") or {}
    space_memory = {
        **row,
        "arm": "memory",
        "restored": body.get("restored"),
        "restored_kv": body.get("restored_kv"),
        "second_turn_ms": memory_turn_ms,
        "cached_tokens": meta.get("cached_tokens"),
    }
    names[memory_session] = space_memory

    fresh_session = f"e2f-{mode}-{length}-{index}"
    status, body = create_with_retry(client, fresh_session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"create {fresh_session}: {status} {body}")
    fresh_ms, fresh_body = _turn(client, fresh_session, prompt + output + suffix)
    meta = fresh_body.get("meta_info") or {}
    names[fresh_session] = {
        **row,
        "arm": "recompute",
        "restored": False,
        "restored_kv": False,
        "second_turn_ms": fresh_ms,
        "cached_tokens": meta.get("cached_tokens"),
        "prompt_tokens": meta.get("prompt_tokens"),
    }

    resident_session = f"e2r-{mode}-{length}-{index}"
    status, body = create_with_retry(client, resident_session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"create {resident_session}: {status} {body}")
    _, first = _turn(client, resident_session, prompt)
    output = list(first.get("output_ids") or [])
    resident_ms, resident_body = _turn(client, resident_session, prompt + output + suffix)
    names[resident_session] = {
        **row,
        "arm": "resident",
        "restored": False,
        "restored_kv": False,
        "second_turn_ms": resident_ms,
        "cached_tokens": (resident_body.get("meta_info") or {}).get("cached_tokens"),
    }
    summary = {
        "mode": mode,
        "length": length,
        "memory_bytes": memory_bytes,
        "kv_bytes": kv_bytes,
        "kv_turn_ms": turn_ms,
        "mem_turn_ms": memory_turn_ms,
        "recompute_ms": fresh_ms,
        "resident_ms": resident_ms,
        "cached_tokens": row.get("cached_tokens"),
        "kv_cached_tokens": row.get("kv_cached_tokens"),
        "restored": row.get("restored"),
        "restored_kv": row.get("restored_kv"),
    }
    return summary, names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lengths", default="512,1024,2048,4096,8192")
    parser.add_argument("--modes", default="disk,staged", help="disk and/or staged prefetch")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    lengths = [int(value) for value in args.lengths.split(",")]
    modes = args.modes.split(",")
    results = {"config": vars(args), "rows": {}}
    table = []
    for mode in modes:
        env = {"MEMT_PREFETCH_SESSIONS": "0" if mode == "disk" else "2"}
        server = Server(
            model=args.model,
            port=args.port,
            state_dir=args.state_dir if args.state_dir and len(modes) == 1 else None,
            capacity=2,
            env={**env, "MEMT_SNAPSHOT_RETENTION": "0"},
            extra_args=["--random-seed", "42"],
        )
        try:
            server.start()
            client = Client(server.port)
            for index, length in enumerate(lengths):
                summary, names = measure_length(client, server, length, mode, index)
                results["rows"][f"{mode}-{length}"] = names
                table.append(
                    {
                        "mode": summary["mode"],
                        "len": summary["length"],
                        "kv_MB": round(summary["kv_bytes"] / 1e6, 1),
                        "mem_KB": round(summary["memory_bytes"] / 1e3, 1),
                        "kv_turn": round(summary["kv_turn_ms"], 1),
                        "mem_turn": round(summary["mem_turn_ms"], 1),
                        "recompute": round(summary["recompute_ms"], 1),
                        "resident": round(summary["resident_ms"], 1),
                        "cached": summary["cached_tokens"],
                        "restored_kv": summary["restored_kv"],
                    }
                )
        finally:
            server.stop()
            if not args.keep:
                server.cleanup()

    print_table(
        table,
        ["mode", "len", "kv_MB", "mem_KB", "kv_turn", "mem_turn", "recompute", "resident", "cached", "restored_kv"],
    )
    for mode in modes:
        rows = [row for row in table if row["mode"] == mode]
        crossovers = [row for row in rows if row["kv_turn"] < row["recompute"]]
        print(
            f"{mode}: KV restore beats recompute from "
            f"{crossovers[0]['len'] if crossovers else 'not within measured lengths'}"
        )
    path = write_result("e2-crossover", results)
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
