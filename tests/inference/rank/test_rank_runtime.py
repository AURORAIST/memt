"""Real Gloo workers exercise admission, publication and snapshot recovery."""

import os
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

from memt_stack.inference.protocol import CapacityError, SessionError, TransactionStatus
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.rank.agreement import RankAgreement, WorkerGroupLost
from memt_stack.inference.runtime.rank.control import dispatch_rank_control
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_fixtures import execution_pool as pool


def run_worker(rank, directory, recovery):
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / f"group-{recovery}").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    os.environ.update(
        MEMT_MEMORY_ENCODING="test",
        MEMT_STATE_DIRECTORY=directory,
        MEMT_HF_SNAPSHOT_IDENTITY="rank-runtime",
    )
    runtime = MemoryRuntime(pool(), ranks=RankAgreement(dist.group.WORLD))
    sessions = runtime.worker_sessions
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=rank),
        forward_stream=SimpleNamespace(synchronize=lambda: None),
        abort_request=lambda request: None,
    )
    check = unittest.TestCase()
    # A worker-local allocation makes the same logical session occupy different slots.
    if rank:
        runtime.pool.take_slot()
    sessions.create("a")
    sessions.begin("a", "t")
    published = sessions.sessions["a"]

    def command(action, **args):
        envelope = dict(session="a", transaction="t", action=action)
        envelope.update(args)
        with patch("torch.cuda.stream", return_value=nullcontext()):
            return dispatch_rank_control(scheduler, envelope, action)

    if recovery:
        command("import", file="confirmed.safetensors", encoding="test")
        command("publish")
        record = sessions.states.resolve(sessions.sessions["a"])
        for layer in runtime.pool.storage:
            check.assertTrue(
                torch.all(runtime.pool.read_layer(record.physical.slot_id, layer) == 2)
            )
        # A replaced snapshot can have the same model identity, shapes and name.
        # Each worker must agree on the contents it actually imported.
        split_directory = Path(directory) / f"replica-{rank}"
        os.environ["MEMT_STATE_DIRECTORY"] = str(split_directory)
        from memt_stack.inference.runtime.state.snapshot import export_state

        for layer in runtime.pool.storage:
            runtime.pool.write_layer(
                record.physical.slot_id,
                layer,
                torch.full(runtime.pool.geometry.layer_shapes[layer], float(rank + 1)),
            )
        export_state(
            sessions.states,
            record.handle,
            "split.safetensors",
            directory=split_directory,
            identity="rank-runtime",
        )
        sessions.begin("a", "t")
        with check.assertRaises(WorkerGroupLost):
            command("import", file="split.safetensors", encoding="test")
        runtime.close()
        dist.destroy_process_group()
        return

    with check.assertRaises(SessionError):
        command("publish")
    check.assertFalse(runtime.ranks.failed)
    check.assertEqual(command("status")["status"], TransactionStatus.OPEN)

    rid = "memt|a|commit:1|c"
    sessions.prepare(rid, "t")
    candidate = sessions.transactions["a"].candidate
    acquire = runtime.residency.acquire

    def admit(*args, **kwargs):
        if rank:
            raise CapacityError("injected capacity failure")
        return acquire(*args, **kwargs)

    with (
        patch.object(runtime.residency, "acquire", admit),
        check.assertRaises(CapacityError),
    ):
        runtime.begin(batch([rid]))
    check.assertFalse(runtime.residency.pins._active)
    check.assertIsNone(sessions.states.resolve(candidate).pending)

    sessions.memory_read["a"] = bool(rank)
    with check.assertRaisesRegex(SessionError, "metadata differs"):
        runtime.begin(batch([rid]))
    check.assertIsNone(sessions.states.resolve(candidate).pending)
    check.assertFalse(runtime.residency.pins._active)
    sessions.memory_read["a"] = True

    def forward(*, fail):
        runtime.begin(batch([rid]))
        for layer in runtime.pool.storage:
            if fail and rank and layer == 5:
                break
            runtime.run_layer(layer, torch.ones(1, 2), torch.empty(1, 2), Compute())
        runtime.finish(True)

    with check.assertRaises(SessionError):
        forward(fail=True)
    check.assertEqual(sessions.status("a")["status"], TransactionStatus.ABORTED)
    check.assertEqual(sessions.sessions["a"], published)
    sessions.begin("a", "t")
    sessions.prepare(rid, "t")
    forward(fail=False)
    if rank == 0:
        sessions.fence("a")
    with check.assertRaises(SessionError):
        command("publish")
    check.assertEqual(sessions.sessions["a"], published)
    sessions.fence("a")
    command("publish")
    command("export", transaction=None, file="confirmed.safetensors", encoding="test")
    dist.barrier()

    sessions.begin("a", "t")
    sessions.prepare(rid, "t")
    forward(fail=False)
    sessions.fence("a")
    apply = sessions.commit_publish

    def fail_after_swap(*args):
        old = apply(*args)
        if rank:
            os._exit(0)  # Simulate abrupt worker loss inside the commit decision.
        return old

    with (
        patch.object(sessions, "commit_publish", fail_after_swap),
        check.assertRaises(WorkerGroupLost),
    ):
        command("publish")
    with check.assertRaises(WorkerGroupLost):
        runtime.begin(batch([]))
    dist.destroy_process_group()


@unittest.skipUnless(dist.is_gloo_available(), "Gloo required")
class RankRuntimeTests(unittest.TestCase):
    def test_failed_rank_and_fresh_group_snapshot_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            for recovery in (False, True):
                mp.spawn(run_worker, args=(directory, recovery), nprocs=2)


class RankAgreementTests(unittest.TestCase):
    def agreement(self):
        agreement = RankAgreement()
        agreement.size = 2
        return agreement

    @staticmethod
    def gather_same(output, vote, group=None):
        output[:] = [vote, vote]

    def test_unanimous_business_rejection_keeps_the_group_usable(self):
        for kind in (SessionError, ValueError):
            agreement = self.agreement()

            def reject():
                raise kind("invalid request")

            with patch("torch.distributed.all_gather_object", self.gather_same):
                with self.assertRaises(kind):
                    agreement.run(
                        "publish", reject, mutating=True, unchanged=lambda: True
                    )
                self.assertFalse(agreement.failed)
                self.assertEqual(agreement.run("status", lambda: "ready"), "ready")

    def test_unchanged_failed_rank_cannot_hide_a_successful_mutation_elsewhere(self):
        agreement = self.agreement()

        def reject():
            raise SessionError("rejected locally")

        def mixed(output, vote, group=None):
            output[:] = [vote, ("publish", None, None, False)]

        with patch("torch.distributed.all_gather_object", mixed):
            with self.assertRaises(WorkerGroupLost):
                agreement.run("publish", reject, mutating=True, unchanged=lambda: True)
        self.assertTrue(agreement.failed)

    def test_unanimous_failure_after_mutation_requires_group_recovery(self):
        agreement = self.agreement()

        def fail():
            raise SessionError("failed after write")

        with patch("torch.distributed.all_gather_object", self.gather_same):
            with self.assertRaises(WorkerGroupLost):
                agreement.run("import", fail, mutating=True, unchanged=lambda: False)
        self.assertTrue(agreement.failed)
