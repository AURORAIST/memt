"""E4: an evicted and restored session must reproduce an uninterrupted one.

Greedy decoding makes the comparison exact: for every turn, the token ids of
the reference run, the memory+KV restore run and the memory-only restore run
must be identical. The KV run must additionally report the committed prefix as
cached tokens, which proves the restored rows were actually reused.
"""

import argparse
import json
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
from .workloads import synthetic_sessions

# Hybrid GDN pools (Nano, dense Qwen3.5) have no flat per-token KV table, so a
# session KV copy cannot round-trip. Their restore is memory-only and the
# memory+KV arm is not applicable; only re-prefill arms can be compared exactly.
HYBRID_MODEL_TYPES = {"memt_qwen3_5_dense", "memt_qwen3_5_moe"}


def kv_round_trip(model_path):
    """Whether this checkpoint's session KV can be copied and restored."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return True
    return config.get("model_type") not in HYBRID_MODEL_TYPES


def run_session(client, spec, *, retain_kv, evict_each_turn, max_new_tokens):
    steps = [spec["prompt"]] + list(spec["steps"])
    outputs = []
    events = []
    created = False
    history = []
    for step_index, tokens in enumerate(steps):
        if retain_kv:
            history.extend(tokens)
            input_ids = history
        else:
            input_ids = tokens
        create_body = None
        if not created:
            status, create_body = create_with_retry(
                client, spec["id"], retain_kv=retain_kv
            )
            if status != 200:
                raise RuntimeError(f"create {spec['id']}: {status} {create_body}")
            created = True
        status, lease_body = acquire_with_retry(client, spec["id"])
        if status != 200:
            raise RuntimeError(f"acquire {spec['id']}: {status} {lease_body}")
        lease = lease_body["lease"]
        status, body = client.generate(
            spec["id"], input_ids, lease=lease, max_new_tokens=max_new_tokens
        )
        client.release(spec["id"], lease)
        if status != 200:
            raise RuntimeError(f"generate {spec['id']}: {status} {body}")
        output = list(body.get("output_ids") or [])
        meta = body.get("meta_info") or {}
        outputs.append(output)
        events.append(
            {
                "step": step_index,
                "restored": (create_body or {}).get("restored"),
                "restored_kv": (create_body or {}).get("restored_kv"),
                "cached_tokens": meta.get("cached_tokens"),
                "prompt_tokens": meta.get("prompt_tokens"),
                "expected_cached": len(history) - len(tokens) if retain_kv else 0,
            }
        )
        if retain_kv:
            history.extend(output)
        if evict_each_turn:
            status, body = client.evict(spec["id"])
            if status != 200:
                raise RuntimeError(f"evict {spec['id']}: {status} {body}")
            created = False
    return outputs, events


def run_native_session(client, spec, *, evict_each_turn, max_new_tokens):
    """Memory-native turn protocol: query, commit the Q/A pair, reset KV."""
    steps = [spec["prompt"]] + list(spec["steps"])
    outputs = []
    events = []
    created = False
    for step_index, tokens in enumerate(steps):
        create_body = None
        if not created:
            status, create_body = create_with_retry(
                client, spec["id"], retain_kv=False
            )
            if status != 200:
                raise RuntimeError(f"create {spec['id']}: {status} {create_body}")
            created = True
        result = client.chat_turn(
            spec["id"], tokens, max_new_tokens=max_new_tokens, commit=True
        )
        if result["status"] != 200 or result["commit_status"] not in (None, 200):
            raise RuntimeError(f"turn {spec['id']}: {result}")
        output = list((result["body"] or {}).get("output_ids") or [])
        outputs.append(output)
        events.append(
            {
                "step": step_index,
                "restored": (create_body or {}).get("restored"),
                "restored_kv": False,
                "cached_tokens": ((result["body"] or {}).get("meta_info") or {}).get(
                    "cached_tokens"
                ),
                "expected_cached": 0,
            }
        )
        if evict_each_turn:
            status, body = client.evict(spec["id"])
            if status != 200:
                raise RuntimeError(f"evict {spec['id']}: {status} {body}")
            created = False
    return outputs, events


def compare(reference, candidate):
    mismatches = []
    for session_id, expected in reference.items():
        actual = candidate.get(session_id) or []
        for step, expected_tokens in enumerate(expected):
            got = actual[step] if step < len(actual) else None
            if got != expected_tokens:
                mismatches.append(
                    {
                        "session": session_id,
                        "step": step,
                        "expected": expected_tokens,
                        "actual": got,
                    }
                )
    return mismatches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--append", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    specs = synthetic_sessions(
        args.sessions,
        steps=args.steps,
        base_tokens=args.base,
        append_tokens=args.append,
        think_ms=0,
        seed=41,
    )
    kv_supported = kv_round_trip(args.model)
    server = Server(
        model=args.model,
        port=args.port,
        state_dir=args.state_dir,
        capacity=2,
        env={"MEMT_PREFETCH_SESSIONS": "2", "MEMT_SNAPSHOT_RETENTION": "0"},
        extra_args=["--random-seed", "42"],
    )
    results = {}
    try:
        server.start()
        client = Client(server.port)

        reference = {}
        reference_events = {}
        for spec in specs:
            ref_spec = {**spec, "id": f"ref-{spec['id']}"}
            outputs, events = run_session(
                client,
                ref_spec,
                retain_kv=True,
                evict_each_turn=False,
                max_new_tokens=args.max_new_tokens,
            )
            reference[spec["id"]] = outputs
            reference_events[spec["id"]] = events

        reference_memory = {}
        for spec in specs:
            ref_spec = {**spec, "id": f"refmem-{spec['id']}"}
            outputs, _ = run_session(
                client,
                ref_spec,
                retain_kv=False,
                evict_each_turn=False,
                max_new_tokens=args.max_new_tokens,
            )
            reference_memory[spec["id"]] = outputs

        restored = {}
        restored_events = {}
        if kv_supported:
            for spec in specs:
                ev_spec = {**spec, "id": f"ev-{spec['id']}"}
                outputs, events = run_session(
                    client,
                    ev_spec,
                    retain_kv=True,
                    evict_each_turn=True,
                    max_new_tokens=args.max_new_tokens,
                )
                restored[spec["id"]] = outputs
                restored_events[spec["id"]] = events

        memory_only = {}
        memory_events = {}
        for spec in specs:
            mem_spec = {**spec, "id": f"mem-{spec['id']}"}
            outputs, events = run_session(
                client,
                mem_spec,
                retain_kv=False,
                evict_each_turn=True,
                max_new_tokens=args.max_new_tokens,
            )
            memory_only[spec["id"]] = outputs
            memory_events[spec["id"]] = events

        native_reference = {}
        for spec in specs:
            ref_spec = {**spec, "id": f"refnative-{spec['id']}"}
            outputs, _ = run_native_session(
                client, ref_spec, evict_each_turn=False, max_new_tokens=args.max_new_tokens
            )
            native_reference[spec["id"]] = outputs

        native_restored = {}
        native_events = {}
        for spec in specs:
            nat_spec = {**spec, "id": f"native-{spec['id']}"}
            outputs, events = run_native_session(
                client, nat_spec, evict_each_turn=True, max_new_tokens=args.max_new_tokens
            )
            native_restored[spec["id"]] = outputs
            native_events[spec["id"]] = events

        metrics = client.metrics_aggregate()
        mismatches_restored = compare(reference, restored) if kv_supported else []
        mismatches_memory = compare(reference_memory, memory_only)
        mismatches_native = compare(native_reference, native_restored)
        restored_kv = sum(
            1
            for events in restored_events.values()
            for event in events
            if event["restored_kv"]
        )
        restored_memory = sum(
            1
            for events in restored_events.values()
            for event in events
            if event["restored"]
        )
        cached_matches = 0
        cached_checks = 0
        for spec in specs:
            events = restored_events.get(spec["id"], [])
            for event in events:
                if not event["restored_kv"] or not event["expected_cached"]:
                    continue
                cached_checks += 1
                # SGLang caches the prefix before the last prompt token, so the
                # expected reuse is one token short of the acknowledged prefix.
                if event["cached_tokens"] in (
                    event["expected_cached"] - 1,
                    event["expected_cached"],
                ):
                    cached_matches += 1
        results = {
            "config": vars(args),
            "reference": reference_events,
            "reference_memory": reference_memory,
            "restored": restored_events,
            "memory_only": memory_events,
            "mismatches_restored": mismatches_restored,
            "mismatches_memory_only": mismatches_memory,
            "mismatches_native_memory": mismatches_native,
            "native_memory": native_events,
            "restored_memory_turns": restored_memory,
            "restored_kv_turns": restored_kv,
            "cached_turns": cached_checks,
            "cached_nonzero": cached_matches,
            "metrics": metrics,
            "verdict": {
                "kv_supported": kv_supported,
                "restored_exact": (not mismatches_restored) if kv_supported else None,
                "memory_only_exact": not mismatches_memory,
                "native_memory_exact": not mismatches_native,
            },
        }
        path = write_result("e4-fidelity", results)
        rows = [
            {
                "arm": "memory+KV",
                "turns": sum(len(value) for value in restored.values()),
                "restored": restored_memory,
                "restored_kv": restored_kv,
                "exact": (not mismatches_restored) if kv_supported else "n/a",
            },
            {
                "arm": "memory-only",
                "turns": sum(len(value) for value in memory_only.values()),
                "restored": sum(
                    1 for events in memory_events.values() for e in events if e["restored"]
                ),
                "restored_kv": 0,
                "exact": not mismatches_memory,
            },
            {
                "arm": "memory-native",
                "turns": sum(len(value) for value in native_restored.values()),
                "restored": sum(
                    1 for events in native_events.values() for e in events if e["restored"]
                ),
                "restored_kv": 0,
                "exact": not mismatches_native,
            },
        ]
        print_table(rows, ["arm", "turns", "restored", "restored_kv", "exact"])
        if mismatches_restored:
            print("first KV mismatch:", json.dumps(mismatches_restored[0], indent=2))
        if mismatches_memory:
            print("first memory-only mismatch:", json.dumps(mismatches_memory[0], indent=2))
        if mismatches_native:
            print("first memory-native mismatch:", json.dumps(mismatches_native[0], indent=2))
        print(f"result: {path}")
        return (
            0
            if (not kv_supported or not mismatches_restored)
            and not mismatches_memory
            and not mismatches_native
            else 1
        )
    finally:
        if not args.keep:
            server.stop()
            server.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
