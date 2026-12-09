"""Crash recovery across real Gloo workers and a durable decision journal.

For each crash boundary this script starts two workers over a shared CPU state
pool, kills rank 1 with SIGKILL inside that boundary, then starts a fresh group
that rebuilds from the confirmed snapshot and replays the journal. It asserts:

* a transaction is published at most once across crash and recovery,
* recovered memory equals the confirmed snapshot on every rank,
* an incarnation fenced by the old epoch cannot re-enter the group,
* no state slot leaks.

Boundaries: ``prepare`` (before the publication decision), ``commit`` (after
the decision was fsynced but before every rank applied it), and ``restore``
(inside the snapshot import of the first recovery attempt).

Usage:
    python tests/integration/multiprocess_recovery.py
"""

import hashlib
import json
import os
import signal
import sys
import tempfile
import unittest
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from memt_sglang.protocol import SessionError, TransactionStatus  # noqa: E402
from memt_sglang.runtime.execution.executor import MemoryRuntime  # noqa: E402
from memt_sglang.runtime.rank.agreement import (  # noqa: E402
    RankAgreement,
    WorkerGroupLost,
)
from memt_sglang.runtime.rank.control import dispatch_rank_control  # noqa: E402
from memt_sglang.runtime.rank.supervisor import (  # noqa: E402
    RankSupervisor,
    Restore,
)
from memt_sglang.runtime.state.decisions import DecisionLog  # noqa: E402
from tests.fixtures.state_fixtures import Compute, batch  # noqa: E402
from tests.fixtures.state_fixtures import execution_pool as pool

IDENTITY = "multiprocess-recovery"
WORLD_SIZE = 2
CRASH_POINTS = ("prepare", "commit", "restore")
TRANSACTION = "t"


def initialize(rank, directory, group):
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / f"group-{group}").as_uri(),
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=20),
    )


def build(rank, journal, directory):
    os.environ.update(
        MEMT_MEMORY_ENCODING="test",
        MEMT_STATE_DIRECTORY=str(Path(directory) / "snapshots"),
        MEMT_HF_SNAPSHOT_IDENTITY=IDENTITY,
    )
    runtime = MemoryRuntime(
        pool(),
        ranks=RankAgreement(dist.group.WORLD, log=DecisionLog(journal)),
    )
    # A worker-local allocation makes the same logical session occupy
    # different physical slots on each rank.
    spare = runtime.pool.take_slot() if rank else None
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=rank),
        forward_stream=SimpleNamespace(synchronize=lambda: None),
        abort_request=lambda request: None,
    )
    return runtime, scheduler, spare


def command(scheduler, action, session="a", **values):
    envelope = dict(action=action, session=session, **values)
    with patch("torch.cuda.stream", return_value=nullcontext()):
        return dispatch_rank_control(
            scheduler, envelope, json.dumps(envelope, sort_keys=True)
        )


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def handle_hashes(runtime, handle):
    record = runtime.worker_sessions.states.resolve(handle)
    return {
        str(layer): digest(runtime.pool.read_layer(record.physical.slot_id, layer))
        for layer, tensor in runtime.pool.storage.items()
    }


def commit_candidate(runtime, scheduler):
    """Fill the candidate deterministically through a real forward step."""
    sessions = runtime.worker_sessions
    command(scheduler, "create", incarnation="inc-crash")
    sessions.begin("a", TRANSACTION)
    rid = "memt|a|commit:1|crash"
    sessions.prepare(rid, TRANSACTION)
    runtime.begin(batch([rid]))
    for layer in runtime.pool.storage:
        runtime.run_layer(layer, torch.ones(1, 2), torch.empty(1, 2), Compute())
    runtime.finish(True)
    sessions.fence("a")


def kill_rank_one(rank, original, *args, **kwargs):
    if rank:
        os.kill(os.getpid(), signal.SIGKILL)
    return original(*args, **kwargs)


def crash_worker(rank, directory, crash_point):
    initialize(rank, directory, f"crash-{crash_point}")
    root = Path(directory)
    runtime, scheduler, spare = build(rank, root / "journal.jsonl", directory)
    sessions = runtime.worker_sessions
    commit_candidate(runtime, scheduler)
    command(
        scheduler,
        "export",
        transaction=TRANSACTION,
        file="confirmed.safetensors",
        encoding="test",
    )
    dist.barrier()
    if rank == 0:
        (root / "baseline.json").write_text(
            json.dumps(
                {
                    "incarnation": "inc-crash",
                    "hashes": handle_hashes(
                        runtime, sessions.transactions["a"].candidate
                    ),
                }
            )
        )
    error = None
    try:
        if crash_point == "prepare":
            original = sessions.prepare_publish
            with patch.object(
                sessions,
                "prepare_publish",
                lambda *args: kill_rank_one(rank, original, *args),
            ):
                command(scheduler, "publish", transaction=TRANSACTION)
        elif crash_point == "commit":
            original = sessions.commit_publish
            with patch.object(
                sessions,
                "commit_publish",
                lambda *args: kill_rank_one(rank, original, *args),
            ):
                command(scheduler, "publish", transaction=TRANSACTION)
        else:
            command(scheduler, "publish", transaction=TRANSACTION)
    except WorkerGroupLost as caught:
        error = str(caught)
    if rank == 0:
        publishes = [
            entry.sequence
            for entry in DecisionLog(root / "journal.jsonl").entries()
            if entry.phase == "publish" and entry.transaction == TRANSACTION
        ]
        (root / f"crash-{crash_point}.json").write_text(
            json.dumps({"error": error, "publishes": len(publishes)})
        )
    try:
        dist.destroy_process_group()
    except Exception:
        pass
    if spare is not None:
        runtime.pool.return_slot(spare)


def recovery_worker(rank, directory, crash_point, attempt):
    initialize(rank, directory, f"recover-{crash_point}-{attempt}")
    root = Path(directory)
    runtime, scheduler, spare = build(rank, root / "journal.jsonl", directory)
    options = {"directory": str(root / "snapshots"), "identity": IDENTITY}
    baseline = json.loads((root / "baseline.json").read_text())
    dying = crash_point == "restore" and attempt == 1
    if dying:
        from memt_sglang.runtime.rank import recovery as recovery_module

        original = recovery_module.import_state
        context = patch.object(
            recovery_module,
            "import_state",
            lambda *args, **kwargs: kill_rank_one(rank, original, *args, **kwargs),
        )
    else:
        context = nullcontext()
    error, replayed = None, None
    with context:
        try:
            replayed = RankSupervisor(
                runtime, log=DecisionLog(root / "journal.jsonl")
            ).recover(
                [
                    Restore(
                        "a",
                        "inc-recovered",
                        "confirmed.safetensors",
                        options,
                    )
                ]
            )
        except WorkerGroupLost as caught:
            error = str(caught)
    if dying:
        if rank == 0:
            (root / f"attempt-{crash_point}-{attempt}.json").write_text(
                json.dumps({"error": error})
            )
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        if spare is not None:
            runtime.pool.return_slot(spare)
        return
    sessions = runtime.worker_sessions
    stale = []
    for call in (
        lambda: sessions.validate_incarnation("a", baseline["incarnation"]),
        lambda: sessions.create("a", incarnation=baseline["incarnation"]),
    ):
        try:
            call()
        except SessionError as caught:
            stale.append(str(caught))
        else:
            stale.append("accepted")
    retry = None
    try:
        retry = command(
            scheduler, "publish", transaction=TRANSACTION, incarnation="inc-recovered"
        )
    except SessionError as caught:
        retry = str(caught)
    hashes = handle_hashes(runtime, sessions.sessions["a"])
    latest = sessions.latest.get("a", {}).get("transaction")
    runtime.close()
    if spare is not None:
        runtime.pool.return_slot(spare)
    report = {
        "hashes": hashes,
        "stale": stale,
        "retry": retry,
        "replayed": replayed,
        "latest": latest,
        "leaked_slots": runtime.pool.capacity - runtime.pool.free_slots,
    }
    (root / f"recovered-{crash_point}-{rank}.json").write_text(json.dumps(report))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def run_group(target, *args):
    """Run both ranks as independent processes and wait for each to exit.

    ``torch.multiprocessing.spawn`` terminates the surviving ranks as soon as
    one dies, which races with the survivor writing its report. A SIGKILLed
    rank is the point of this drill, so the survivor must be allowed to finish.
    """
    context = mp.get_context("spawn")
    processes = [
        context.Process(target=target, args=(rank, *args))
        for rank in range(WORLD_SIZE)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
        if process.is_alive():
            process.terminate()
            process.join()
    return [process.exitcode for process in processes]


class MultiprocessRecoveryTests(unittest.TestCase):
    def case(self, crash_point):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_group(crash_worker, directory, crash_point)
            crash = json.loads((root / f"crash-{crash_point}.json").read_text())
            baseline = json.loads((root / "baseline.json").read_text())
            if crash_point == "prepare":
                self.assertIsNotNone(crash["error"])
                self.assertEqual(crash["publishes"], 0)
            else:
                self.assertEqual(crash["publishes"], 1)
            attempts = 2 if crash_point == "restore" else 1
            for attempt in range(1, attempts + 1):
                run_group(recovery_worker, directory, crash_point, attempt)
            if crash_point == "restore":
                first = json.loads(
                    (root / f"attempt-{crash_point}-1.json").read_text()
                )
                self.assertIsNotNone(first["error"])
            journal = DecisionLog(root / "journal.jsonl").entries()
            publishes = [
                entry
                for entry in journal
                if entry.phase == "publish" and entry.transaction == TRANSACTION
            ]
            self.assertLessEqual(len(publishes), 1)
            reports = [
                json.loads((root / f"recovered-{crash_point}-{rank}.json").read_text())
                for rank in range(WORLD_SIZE)
            ]
            for report in reports:
                self.assertEqual(report["leaked_slots"], 0)
                self.assertEqual(report["hashes"], baseline["hashes"])
                self.assertEqual(
                    report["stale"],
                    ["Stale session incarnation"] * 2,
                )
            decided = bool(publishes)
            self.assertEqual(reports[0]["replayed"], reports[1]["replayed"])
            if decided:
                self.assertEqual(
                    reports[0]["replayed"],
                    [["a", TRANSACTION, str(TransactionStatus.PUBLISHED)]],
                )
                self.assertEqual(reports[0]["latest"], TRANSACTION)
                self.assertEqual(
                    reports[0]["retry"]["status"], str(TransactionStatus.PUBLISHED)
                )
            else:
                self.assertEqual(reports[0]["replayed"], [])
                self.assertNotEqual(reports[0]["latest"], TRANSACTION)
                self.assertIn("Unknown transaction", reports[0]["retry"])

    def test_crash_before_the_publication_decision(self):
        self.case("prepare")

    def test_crash_inside_the_publication_decision(self):
        self.case("commit")

    def test_crash_inside_the_snapshot_restore(self):
        self.case("restore")


if __name__ == "__main__":
    unittest.main()
