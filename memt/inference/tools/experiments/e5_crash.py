"""E5: crash recovery — persisted session state versus a lost GPU-only session."""

import argparse
import json
import time

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    create_with_retry,
    print_table,
    write_result,
)
from .workloads import synthetic_sessions


def run_turn(client, session, tokens, history, *, retain_kv=True, max_new_tokens=6):
    if retain_kv:
        history.extend(tokens)
        input_ids = history
    else:
        input_ids = tokens
    status, lease_body = client.acquire(session, ttl=300)
    if status != 200:
        raise RuntimeError(f"acquire {session}: {status} {lease_body}")
    lease = lease_body["lease"]
    status, body = client.generate(
        session, input_ids, lease=lease, max_new_tokens=max_new_tokens
    )
    client.release(session, lease)
    if status != 200:
        raise RuntimeError(f"generate {session}: {status} {body}")
    output = list(body.get("output_ids") or [])
    if retain_kv:
        history.extend(output)
    return output, body


def play(client, session, turns, *, retain_kv=True, max_new_tokens=6):
    history = []
    outputs = []
    status, body = create_with_retry(client, session, retain_kv=retain_kv)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    for tokens in turns:
        output, _ = run_turn(
            client, session, tokens, history, retain_kv=retain_kv, max_new_tokens=max_new_tokens
        )
        outputs.append(output)
    return outputs, history


def _sizes(server, session):
    memory = server.state_dir / f"{session}.safetensors"
    kv = server.state_dir / "kv" / "rank-0" / f"{session}.kv"
    return (
        memory.stat().st_size if memory.is_file() else 0,
        kv.stat().st_size if kv.is_file() else 0,
    )


def scenario_persisted(args, spec, reference):
    server = Server(
        model=args.model,
        capacity=2,
        env={
            "MEMT_PREFETCH_SESSIONS": "0",
            "MEMT_SNAPSHOT_RETENTION": "0",
            # This scenario kills the process right after a clean eviction, so
            # the copy must be durable before ``evict`` returns.
            "MEMT_KV_SYNC": "1",
        },
        extra_args=["--random-seed", "42"],
    )
    try:
        server.start()
        client = Client(server.port)
        turns = [spec["prompt"]] + list(spec["steps"])
        session = "crash-persist"
        history = []
        outputs = []
        status, body = create_with_retry(client, session, retain_kv=True)
        if status != 200:
            raise RuntimeError(f"create {session}: {status} {body}")
        for tokens in turns[:2]:
            output, _ = run_turn(client, session, tokens, history)
            outputs.append(output)
        status, body = client.evict(session)
        if status != 200:
            raise RuntimeError(f"evict {session}: {status} {body}")
        memory_bytes, kv_bytes = _sizes(server, session)
        server.kill()
        server.start()
        client = Client(server.port)
        started = time.perf_counter()
        status, create_body = create_with_retry(client, session, retain_kv=True)
        restore_ms = (time.perf_counter() - started) * 1000.0
        if status != 200:
            raise RuntimeError(f"re-create {session}: {status} {create_body}")
        for tokens in turns[2:]:
            output, _ = run_turn(client, session, tokens, history)
            outputs.append(output)
        match = outputs[2:] == reference[2:]
        return {
            "scenario": "persisted",
            "restored": create_body.get("restored"),
            "restored_kv": create_body.get("restored_kv"),
            "restore_ms": restore_ms,
            "memory_bytes": memory_bytes,
            "kv_bytes": kv_bytes,
            "output_match": match,
            "expected_steps": reference[2:],
            "actual_steps": outputs[2:],
        }
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()


def scenario_no_snapshot(args, spec, reference):
    server = Server(
        model=args.model,
        capacity=2,
        env={"MEMT_PREFETCH_SESSIONS": "0", "MEMT_SNAPSHOT_RETENTION": "0"},
        extra_args=["--random-seed", "42"],
    )
    try:
        server.start()
        client = Client(server.port)
        turns = [spec["prompt"]] + list(spec["steps"])
        session = "crash-nosnap"
        history = []
        outputs = []
        status, body = create_with_retry(client, session, retain_kv=True)
        if status != 200:
            raise RuntimeError(f"create {session}: {status} {body}")
        for tokens in turns[:2]:
            output, _ = run_turn(client, session, tokens, history)
            outputs.append(output)
        replay_tokens = len(history)  # what a stateless client would resend
        server.kill()
        server.start()
        client = Client(server.port)
        status, create_body = create_with_retry(client, session, retain_kv=True)
        if status != 200:
            raise RuntimeError(f"re-create {session}: {status} {create_body}")
        for tokens in turns[2:]:
            output, _ = run_turn(client, session, tokens, history)
            outputs.append(output)
        return {
            "scenario": "no_snapshot",
            "restored": create_body.get("restored"),
            "restored_kv": create_body.get("restored_kv"),
            "replay_tokens": replay_tokens,
            "delta_tokens": len(turns[2]),
            "output_match": outputs[2:] == reference[2:],
            "expected_steps": reference[2:],
            "actual_steps": outputs[2:],
        }
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()


def scenario_crash_during_write(args, delay_ms):
    server = Server(
        model=args.model,
        capacity=2,
        env={"MEMT_PREFETCH_SESSIONS": "0", "MEMT_SNAPSHOT_RETENTION": "0"},
        extra_args=["--random-seed", "42"],
    )
    victim = f"crash-write-{delay_ms}"
    try:
        server.start()
        client = Client(server.port)
        for session, turns in (
            (victim, [[1, 2, 3, 4], [5, 6, 7, 8]]),
            ("crash-filler", [[9, 10, 11, 12]]),
        ):
            status, body = create_with_retry(client, session, retain_kv=True)
            if status != 200:
                raise RuntimeError(f"create {session}: {status} {body}")
            history = []
            for tokens in turns:
                run_turn(client, session, tokens, history)
        status, body = create_with_retry(client, "crash-push", retain_kv=True)
        # ``create`` consumes the evicted ids before replying, so the client
        # cannot see them; an unknown victim status proves the eviction landed.
        victim_status, _ = client.status(victim)
        victim_evicted = victim_status != 200
        memory_before, kv_before = _sizes(server, victim)
        time.sleep(max(0, delay_ms) / 1000.0)
        server.kill()
        server.start()
        client = Client(server.port)
        status, create_body = create_with_retry(client, victim, retain_kv=True)
        memory_bytes, kv_bytes = _sizes(server, victim)
        return {
            "scenario": "crash_during_write",
            "delay_ms": delay_ms,
            "victim_evicted": victim_evicted,
            "memory_before_kill": memory_before,
            "kv_before_kill": kv_before,
            "restored": (create_body or {}).get("restored"),
            "restored_kv": (create_body or {}).get("restored_kv"),
            "memory_bytes": memory_bytes,
            "kv_bytes": kv_bytes,
            "create_status": status,
        }
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--delays", default="0,5,20,50")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    spec = synthetic_sessions(
        1, steps=4, base_tokens=64, append_tokens=32, think_ms=0, seed=91
    )[0]
    turns = [spec["prompt"]] + list(spec["steps"])

    reference_server = Server(
        model=args.model,
        capacity=2,
        env={"MEMT_PREFETCH_SESSIONS": "0", "MEMT_SNAPSHOT_RETENTION": "0"},
        extra_args=["--random-seed", "42"],
    )
    try:
        reference_server.start()
        reference, _ = play(Client(reference_server.port), "crash-ref", turns)
    finally:
        reference_server.stop()
        if not args.keep:
            reference_server.cleanup()

    results = {
        "config": vars(args),
        "reference": reference,
        "scenarios": [
            scenario_persisted(args, spec, reference),
            scenario_no_snapshot(args, spec, reference),
        ],
    }
    for delay in [int(value) for value in args.delays.split(",")]:
        results["scenarios"].append(scenario_crash_during_write(args, delay))

    table = []
    for scenario in results["scenarios"]:
        table.append(
            {
                "scenario": scenario["scenario"],
                "delay_ms": scenario.get("delay_ms", ""),
                "restored": scenario.get("restored"),
                "restored_kv": scenario.get("restored_kv"),
                "exact": scenario.get("output_match", ""),
                "replay_tokens": scenario.get("replay_tokens", ""),
            }
        )
    print_table(table, ["scenario", "delay_ms", "restored", "restored_kv", "exact", "replay_tokens"])
    path = write_result("e5-crash", results)
    print(f"result: {path}")
    print(json.dumps(results["scenarios"][0], indent=2)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
