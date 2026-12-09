"""Soak, abort and recovery drill for one memory session.

Runs a long query/commit/publish loop, periodically aborts a transaction and
round-trips a snapshot through export -> close -> create -> import, then asserts
that no state slot leaked. CPU runs use the reference compute; pass --device cuda
with --checkpoint for real kernels.

Usage:
    python tools/memt_drill.py --iterations 200 --recover-every 20
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from single_user_baseline import Harness  # noqa: E402

from memt_stack.inference.runtime.state.snapshot import export_state, import_state  # noqa: E402

IDENTITY = "drill:single-user"


def _content_sum(registry, handle):
    record = registry.resolve(handle)
    total = 0.0
    for storage in registry.pool.storage.values():
        total += float(storage[record.physical.slot_id].double().sum())
    return total


def _published_version(sessions):
    return sessions.states.resolve(sessions.sessions["a"]).content_version


def run(args):
    harness = Harness(
        device=args.device,
        layers=args.layers,
        heads=args.heads,
        dim=args.dim,
        checkpoint=args.checkpoint,
    )
    sessions = harness.sessions
    registry = sessions.states
    summary = {
        "iterations": args.iterations,
        "publishes": 0,
        "aborts": 0,
        "recoveries": 0,
        "gpu_slots_total": harness.pool.capacity,
    }
    directory = Path(tempfile.mkdtemp(prefix="memt-drill-"))
    recoveries = 0
    try:
        for index in range(1, args.iterations + 1):
            harness.query(baseline=False)
            transaction = f"soak-{index}"
            harness.commit(args.tokens, transaction, baseline=False)
            harness.publish(transaction)
            summary["publishes"] += 1
            if args.abort_every and index % args.abort_every == 0:
                before_handle = sessions.sessions["a"]
                before_version = _published_version(sessions)
                sessions.begin("a", f"abort-{index}")
                sessions.abort("a", f"abort-{index}")
                assert sessions.sessions["a"] == before_handle
                assert _published_version(sessions) == before_version
                summary["aborts"] += 1
            if args.recover_every and index % args.recover_every == 0:
                recoveries += 1
                published = sessions.sessions["a"]
                expected = _content_sum(registry, published)
                export_state(
                    registry,
                    published,
                    f"drill-{recoveries}.safetensors",
                    directory=directory,
                    identity=IDENTITY,
                    overwrite=True,
                )
                sessions.reset("a", close=True)
                sessions.create("a")
                import_state(
                    registry,
                    sessions.sessions["a"],
                    f"drill-{recoveries}.safetensors",
                    directory=directory,
                    identity=IDENTITY,
                )
                actual = _content_sum(registry, sessions.sessions["a"])
                assert actual == expected, (actual, expected)
                summary["recoveries"] += 1
        free_before_close = harness.pool.free_slots
        sessions.reset("a", close=True)
        free_after_close = harness.pool.free_slots
        summary["free_slots_before_close"] = free_before_close
        summary["free_slots_after_close"] = free_after_close
        summary["leaked_slots"] = harness.pool.capacity - free_after_close
        summary["ok"] = summary["leaked_slots"] == 0
    finally:
        harness.close()
    return summary, directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--abort-every", type=int, default=5)
    parser.add_argument("--recover-every", type=int, default=10)
    args = parser.parse_args(argv)
    summary, directory = run(args)
    print(json.dumps({**summary, "snapshot_directory": str(directory)}, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
