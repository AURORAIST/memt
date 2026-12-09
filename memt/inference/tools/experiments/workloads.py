"""Workloads: synthetic agent sessions and TraceLab-shaped replays."""

import gzip
import json
import random
from pathlib import Path

VOCAB = 1000


def token_ids(length, seed):
    """Deterministic pseudo-token ids in a small vocabulary."""
    rng = random.Random(seed)
    return [1 + rng.randrange(VOCAB) for _ in range(max(0, length))]


def synthetic_sessions(
    count,
    *,
    steps=6,
    base_tokens=128,
    append_tokens=48,
    think_ms=20,
    seed=7,
):
    sessions = []
    for index in range(count):
        session_seed = seed * 100003 + index
        sessions.append(
            {
                "id": f"syn-{index:03d}",
                "prompt": token_ids(base_tokens, session_seed),
                "steps": [token_ids(append_tokens, session_seed + step + 1) for step in range(1, steps)],
                "max_new_tokens": 8,
                "think_ms": think_ms,
                "source": "synthetic",
            }
        )
    return sessions


def _round_append(previous_total, record):
    append = record.get("newly_append_tokens")
    total = record.get("input_tokens_total")
    if append is None:
        append = total if previous_total is None else max(0, (total or 0) - previous_total)
    return int(append or 0), int(total or 0)


def _think_ms(previous_events, record, scale=1.0, cap_ms=2000.0):
    if not previous_events:
        return 0
    try:
        from datetime import datetime

        last = previous_events[-1].get("timestamp")
        first = (record.get("timing_events") or [{}])[0].get("timestamp")
        if not last or not first:
            return 0
        delta = (
            datetime.fromisoformat(first.replace("Z", "+00:00"))
            - datetime.fromisoformat(last.replace("Z", "+00:00"))
        ).total_seconds() * 1000.0
        return int(max(0.0, min(cap_ms, delta * scale)))
    except (KeyError, TypeError, ValueError):
        return 0


def load_tracelab(
    path,
    *,
    limit=16,
    steps=6,
    max_total_tokens=16384,
    output_tokens_cap=16,
    think_scale=0.02,
    seed=11,
):
    """Group TraceLab rounds into sessions and replay only token counts.

    The trace carries token accounting, not prompt text, so this adapter keeps
    the arrival shape (round count, append size, think gaps) and maps each
    length to deterministic synthetic token ids.
    """
    sessions = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            sessions.setdefault(record["session_id"], []).append(record)

    eligible = []
    for session_id, rounds in sessions.items():
        rounds.sort(key=lambda item: item.get("round_index", 0))
        if len(rounds) < max(2, steps):
            continue
        if max((item.get("input_tokens_total") or 0) for item in rounds) > max_total_tokens:
            continue
        eligible.append((session_id, rounds))
    eligible.sort(key=lambda pair: pair[0])

    specs = []
    for index, (session_id, rounds) in enumerate(eligible[:limit]):
        previous_total = None
        previous_events = None
        prompt = []
        append_steps = []
        think_ms = 0
        for step_index, record in enumerate(rounds[:steps]):
            append, total = _round_append(previous_total, record)
            if step_index == 0:
                prompt = token_ids(append, seed * 100003 + index)
            else:
                append_steps.append(token_ids(append, seed * 100003 + index + step_index))
                think_ms = max(think_ms, _think_ms(previous_events, record, scale=think_scale))
            previous_total = total
            previous_events = record.get("timing_events") or previous_events
        specs.append(
            {
                "id": f"trace-{index:03d}",
                "prompt": prompt,
                "steps": append_steps,
                "max_new_tokens": min(output_tokens_cap, int(rounds[0].get("output_tokens") or 8)),
                "think_ms": think_ms or 0,
                "source": session_id,
            }
        )
    return specs


def load_trace(path, **kwargs):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return load_tracelab(path, **kwargs)
