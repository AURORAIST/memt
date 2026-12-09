"""E4b: does a bounded session state still answer a question from long ago?

E4 compares token-level fidelity of a state round trip. This experiment asks the
quality question the bounded-state claim depends on: after a fact is introduced,
does a session that keeps only its O(1) latent state still answer a recall
question as the gap grows, compared with a session that keeps native KV and with
a stateless full-history replay?

Arms:
    kv        retain native KV, no eviction (quality reference)
    kv-evict  retain KV, evict and restore every turn
    memory    commit each turn, evict, continue from the latent state only
    replay    stateless full-history prefill of the same conversation

Turns use the checkpoint's chat template. The question is multiple choice so a
0.5B model can answer it reliably; accuracy is scored on a standalone A-D letter
in the generated text. State bytes are read from the evicted files, so the table
shows the actual per-session footprint.

Note: this harness measures the serving path, not the memory model. The bundled
adapted checkpoints ship an untrained (near-zero) memory block, so their memory
row reflects a context-free model. MemT-1.0's quality result
(arXiv:2610.26825) is inherited; use official or trained weights to check that
serving preserves it.

Usage:
    MEMT_MODEL_ROOT=/models PYTHONPATH=$PWD \
        python -m tools.experiments.e4b_recall --sessions 4
"""

import argparse
import random
import re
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

FILLERS = (
    "The project name is bluebird.",
    "The office is on the third floor.",
    "Lunch is at noon today.",
    "The build finished without warnings.",
    "The meeting moved to Thursday.",
    "The report is two pages long.",
    "The weather is mild this week.",
    "The backup completed last night.",
)


def _encode(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _decode(tokenizer, output_ids):
    return tokenizer.decode(output_ids, skip_special_tokens=True)


def _choose(tokenizer, output_ids):
    text = _decode(tokenizer, output_ids).upper()
    match = re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else None


def _correct(tokenizer, output_ids, spec):
    """A reply counts if it names the right option or states the code."""
    if _choose(tokenizer, output_ids) == spec["correct"]:
        return True
    digits = re.sub(r"\D", "", _decode(tokenizer, output_ids))
    return spec["code"] in digits


def _specs(sessions, distance, filler_repeat, seed=71):
    """One conversation per session: fact, fillers, then a recall question."""
    rng = random.Random(seed)
    specs = []
    for index in range(sessions):
        code = f"{rng.randrange(1000, 9999)}"
        correct = "ABCD"[index % 4]
        options = [f"{rng.randrange(1000, 9999)}" for _ in range(4)]
        options["ABCD".index(correct)] = code
        prompts = [f"Remember this access code for later: {code}."]
        for _ in range(distance):
            prompts.append(" ".join([rng.choice(FILLERS)] * filler_repeat))
        prompts.append(
            "Earlier I gave you an access code. Which one is it? "
            + " ".join(f"{letter}) {value}" for letter, value in zip("ABCD", options))
            + " Answer with one letter."
        )
        specs.append(
            {
                "id": f"e4b-{distance}-{index}",
                "code": code,
                "correct": correct,
                "prompts": prompts,
            }
        )
    return specs


def run_kv(client, spec, tokenizer, *, evict_each_turn, max_new_tokens):
    session = spec["id"]
    status, body = create_with_retry(client, session, retain_kv=True)
    if status != 200:
        raise RuntimeError(f"create {session}: {status} {body}")
    messages = []
    outputs = []
    latencies = []
    created = True
    for text in spec["prompts"]:
        messages.append({"role": "user", "content": text})
        if not created:
            status, body = create_with_retry(client, session, retain_kv=True)
            if status != 200:
                raise RuntimeError(f"restore {session}: {status} {body}")
            created = True
        status, lease_body = acquire_with_retry(client, session)
        if status != 200:
            raise RuntimeError(f"acquire {session}: {status} {lease_body}")
        lease = lease_body["lease"]
        started = time.perf_counter()
        status, body = client.generate(
            session,
            _encode(tokenizer, messages),
            lease=lease,
            max_new_tokens=max_new_tokens,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        client.release(session, lease)
        if status != 200:
            raise RuntimeError(f"generate {session}: {status} {body}")
        output = list(body.get("output_ids") or [])
        outputs.append(output)
        messages.append({"role": "assistant", "content": _decode(tokenizer, output)})
        if evict_each_turn:
            status, _ = client.evict(session)
            if status != 200:
                raise RuntimeError(f"evict {session}: {status}")
            created = False
    return outputs, latencies


def run_memory(client, spec, tokenizer, *, max_new_tokens):
    session = spec["id"]
    created = False
    outputs = []
    latencies = []
    for text in spec["prompts"]:
        if not created:
            status, body = create_with_retry(client, session, retain_kv=False)
            if status != 200:
                raise RuntimeError(f"restore {session}: {status} {body}")
            created = True
        messages = [{"role": "user", "content": text}]
        started = time.perf_counter()
        result = client.chat_turn(
            session, _encode(tokenizer, messages), max_new_tokens=max_new_tokens
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        if result["status"] != 200 or result["commit_status"] not in (None, 200):
            raise RuntimeError(f"turn {session}: {result}")
        outputs.append(list((result["body"] or {}).get("output_ids") or []))
        status, _ = client.evict(session)
        if status != 200:
            raise RuntimeError(f"evict {session}: {status}")
        created = False
    return outputs, latencies


def run_replay(client, spec, tokenizer, messages, *, max_new_tokens):
    started = time.perf_counter()
    status, body = client.generate_native(
        _encode(tokenizer, messages), max_new_tokens=max_new_tokens, ignore_eos=False
    )
    latency = (time.perf_counter() - started) * 1000.0
    if status != 200:
        raise RuntimeError(f"replay {spec['id']}: {status} {body}")
    return list(body.get("output_ids") or []), latency


def _state_bytes(state_dir, session):
    root = Path(state_dir)
    total = 0
    for path in (
        root / f"{session}.safetensors",
        root / "kv" / "rank-0" / f"{session}.kv",
    ):
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def _sample(distance, arm, spec, tokenizer, output_ids):
    return {
        "distance": distance,
        "arm": arm,
        "correct": spec["correct"],
        "answer": _choose(tokenizer, output_ids),
        "output": _decode(tokenizer, output_ids),
    }


def _row(distance, arm, values, latencies, state_bytes):
    return {
        "distance": distance,
        "arm": arm,
        "accuracy": sum(values) / len(values) if values else 0.0,
        "sessions": len(values),
        "recall_latency_mean_ms": (
            sum(latencies) / len(latencies) if latencies else 0.0
        ),
        "state_mb": round(state_bytes / (1024 * 1024), 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--distances", default="1,2,4,8")
    parser.add_argument("--filler-repeat", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    distances = [int(value) for value in args.distances.split(",") if value]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    server = Server(
        model=args.model,
        port=args.port,
        state_dir=args.state_dir,
        capacity=8,
        env={"MEMT_SNAPSHOT_RETENTION": "0", "MEMT_KV_RETAIN_MAX_TOKENS": "0"},
        extra_args=["--random-seed", "42"],
    )
    rows = []
    samples = []
    results = {"config": vars(args), "rows": rows, "samples": samples}
    try:
        server.start()
        client = Client(server.port)
        for distance in distances:
            specs = _specs(args.sessions, distance, args.filler_repeat)
            arms = {"kv": [], "kv-evict": [], "memory": [], "replay": []}
            latencies = {arm: [] for arm in arms}
            state_bytes = {arm: 0 for arm in arms}
            for spec in specs:
                kv_id = spec["id"] + "-kv"
                reference, kv_latency = run_kv(
                    client,
                    {**spec, "id": kv_id},
                    tokenizer,
                    evict_each_turn=False,
                    max_new_tokens=args.max_new_tokens,
                )
                arms["kv"].append(_correct(tokenizer, reference[-1], spec))
                latencies["kv"].append(kv_latency[-1])
                samples.append(_sample(distance, "kv", spec, tokenizer, reference[-1]))

                messages = []
                for text, output in zip(spec["prompts"][:-1], reference[:-1]):
                    messages.append({"role": "user", "content": text})
                    messages.append(
                        {"role": "assistant", "content": _decode(tokenizer, output)}
                    )
                messages.append({"role": "user", "content": spec["prompts"][-1]})
                replay_output, replay_latency = run_replay(
                    client,
                    spec,
                    tokenizer,
                    messages,
                    max_new_tokens=args.max_new_tokens,
                )
                arms["replay"].append(_correct(tokenizer, replay_output, spec))
                latencies["replay"].append(replay_latency)
                samples.append(
                    _sample(distance, "replay", spec, tokenizer, replay_output)
                )

                ev_id = spec["id"] + "-ev"
                restored, restored_latency = run_kv(
                    client,
                    {**spec, "id": ev_id},
                    tokenizer,
                    evict_each_turn=True,
                    max_new_tokens=args.max_new_tokens,
                )
                arms["kv-evict"].append(_correct(tokenizer, restored[-1], spec))
                latencies["kv-evict"].append(restored_latency[-1])
                samples.append(
                    _sample(distance, "kv-evict", spec, tokenizer, restored[-1])
                )
                state_bytes["kv-evict"] = max(
                    state_bytes["kv-evict"], _state_bytes(server.state_dir, ev_id)
                )

                mem_id = spec["id"] + "-mem"
                memory, memory_latency = run_memory(
                    client,
                    {**spec, "id": mem_id},
                    tokenizer,
                    max_new_tokens=args.max_new_tokens,
                )
                arms["memory"].append(_correct(tokenizer, memory[-1], spec))
                latencies["memory"].append(memory_latency[-1])
                samples.append(_sample(distance, "memory", spec, tokenizer, memory[-1]))
                state_bytes["memory"] = max(
                    state_bytes["memory"], _state_bytes(server.state_dir, mem_id)
                )
                client.close(kv_id)
            for arm, values in arms.items():
                rows.append(
                    _row(distance, arm, values, latencies[arm], state_bytes[arm])
                )
        path = write_result("e4b-recall", results)
        print_table(
            rows,
            [
                "distance",
                "arm",
                "accuracy",
                "sessions",
                "recall_latency_mean_ms",
                "state_mb",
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
