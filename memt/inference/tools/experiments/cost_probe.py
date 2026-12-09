"""Measure the cost parameters of the session-memory placement model.

For each context length this probe times, on one server:

    prefill        stateless full-history prefill (compute per token)
    kv capture     evict a session that retains native KV
    kv restore     create that session again
    mem capture    evict a committed memory-only session
    mem restore    create that session again
    bytes          per-session footprint after eviction

The numbers feed `tools.experiments.policy_model`, which derives the context
threshold where retaining KV stops paying for itself. Run it on the target
hardware before the capacity experiments; the threshold is hardware-specific.

Usage:
    MEMT_MODEL_ROOT=/models PYTHONPATH=$PWD \
        python -m tools.experiments.cost_probe --contexts 2048,8192,24576
"""

import argparse
import random
import tempfile
import time
from pathlib import Path

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    acquire_with_retry,
    create_with_retry,
    print_table,
    write_result,
)


def _tokens(context, seed=19):
    rng = random.Random(seed + context)
    return [1000 + rng.randrange(20000) for _ in range(context)]


def _mb(path):
    try:
        return Path(path).stat().st_size / (1024 * 1024)
    except OSError:
        return 0.0


def _wait_mb(path, timeout=3.0):
    """KV writes are deferred; wait briefly for the file to land."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        size = _mb(path)
        if size:
            return size
        time.sleep(0.02)
    return _mb(path)


def _kv_path(state_dir, session):
    return Path(state_dir) / "kv" / "rank-0" / f"{session}.kv"


def _memory_path(state_dir, session):
    return Path(state_dir) / f"{session}.safetensors"


def _timed(function):
    started = time.perf_counter()
    result = function()
    return result, (time.perf_counter() - started) * 1000.0


def _kv_cycle(client, state_dir, session, ids, max_new_tokens):
    status, body = create_with_retry(client, session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    status, lease_body = acquire_with_retry(client, session)
    if status != 200:
        raise RuntimeError(f"acquire {session}: {status} {lease_body}")
    lease = lease_body["lease"]
    status, body = client.generate(
        session, ids, lease=lease, max_new_tokens=max_new_tokens
    )
    client.release(session, lease)
    if status != 200:
        raise RuntimeError(f"generate {session}: {status} {body}")
    _, capture_ms = _timed(lambda: client.evict(session))
    (status, body), restore_ms = _timed(
        lambda: create_with_retry(client, session, retain_kv=True)
    )
    if status != 200:
        raise RuntimeError(f"restore {session}: {status} {body}")
    kb = _wait_mb(_kv_path(state_dir, session)) + _mb(_memory_path(state_dir, session))
    client.close(session)
    return capture_ms, restore_ms, kb


def _memory_cycle(client, state_dir, session, ids, max_new_tokens):
    status, body = create_with_retry(client, session, retain_kv=False)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    result = client.chat_turn(session, ids, max_new_tokens=max_new_tokens)
    if result["status"] != 200:
        raise RuntimeError(f"turn {session}: {result}")
    _, capture_ms = _timed(lambda: client.evict(session))
    kb = _mb(_memory_path(state_dir, session))
    (status, body), restore_ms = _timed(
        lambda: create_with_retry(client, session, retain_kv=False)
    )
    if status != 200:
        raise RuntimeError(f"restore {session}: {status} {body}")
    client.close(session)
    return capture_ms, restore_ms, kb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--contexts", default="2048,8192,24576")
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    contexts = [int(value) for value in args.contexts.split(",") if value]
    # Measure KV bytes from an explicit directory: the deferred KV write lands
    # there, while the helper's default temp path is not stable for stat().
    state_dir = args.state_dir or tempfile.mkdtemp(prefix="memt-cost-")
    extra_args = [
        "--random-seed",
        "42",
        "--max-prefill-tokens",
        str(max(contexts) + 1024),
    ]

    server = Server(
        model=args.model,
        port=args.port,
        state_dir=state_dir,
        capacity=2,
        env={"MEMT_SNAPSHOT_RETENTION": "0", "MEMT_KV_RETAIN_MAX_TOKENS": "0"},
        extra_args=extra_args,
    )
    rows = []
    results = {"config": vars(args), "rows": rows}
    try:
        server.start()
        client = Client(server.port)
        for context in contexts:
            ids = _tokens(context)
            _, prefill_ms = _timed(
                lambda: client.generate_native(
                    ids, max_new_tokens=args.max_new_tokens, ignore_eos=True
                )
            )
            kv_capture, kv_restore, kv_mb = _kv_cycle(
                client,
                server.state_dir,
                f"cost-kv-{context}",
                ids,
                args.max_new_tokens,
            )
            mem_capture, mem_restore, mem_mb = _memory_cycle(
                client,
                server.state_dir,
                f"cost-mem-{context}",
                ids,
                args.max_new_tokens,
            )
            rows.append(
                {
                    "context": context,
                    "prefill_ms": prefill_ms,
                    "kv_capture_ms": kv_capture,
                    "kv_restore_ms": kv_restore,
                    "kv_mb": round(kv_mb, 2),
                    "mem_capture_ms": mem_capture,
                    "mem_restore_ms": mem_restore,
                    "mem_mb": round(mem_mb, 2),
                }
            )
        path = write_result("cost-probe", results)
        print_table(
            rows,
            [
                "context",
                "prefill_ms",
                "kv_capture_ms",
                "kv_restore_ms",
                "kv_mb",
                "mem_capture_ms",
                "mem_restore_ms",
                "mem_mb",
            ],
        )
        print(f"result: {path}")
        return 0
    finally:
        if not args.keep:
            server.stop()
            server.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
