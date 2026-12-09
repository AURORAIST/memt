"""Decision journal durability and journal-driven worker group recovery."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from memt_stack.inference.protocol import (
    SessionError,
    StaleSessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.rank.agreement import RankAgreement, WorkerGroupLost
from memt_stack.inference.runtime.rank.supervisor import RankSupervisor, Restore
from memt_stack.inference.runtime.state.decisions import (
    Decision,
    DecisionLog,
    DecisionLogError,
)
from memt_stack.inference.runtime.state.snapshot import export_state
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_fixtures import execution_pool as pool

IDENTITY = "decision-journal"


def content(pool, slot):
    return {
        layer: pool.read_layer(slot, layer).clone()
        for layer, tensor in pool.storage.items()
    }


class DecisionLogTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "tp-0.jsonl"
        self.log = DecisionLog(self.path)

    def tearDown(self):
        self.directory.cleanup()

    def decision(self, sequence, phase="publish", **values):
        return Decision(
            epoch=values.pop("epoch", 0),
            sequence=sequence,
            phase=phase,
            **values,
        )

    def test_append_round_trips_through_a_fresh_reader(self):
        first = self.decision(1, session="a", transaction="t")
        second = self.decision(2, phase="abort", session="b", transaction="u")
        self.log.append(first)
        self.log.append(second)
        self.assertEqual(DecisionLog(self.path).entries(), [first, second])
        self.assertEqual(DecisionLog(self.path).tail_sequence(), 2)

    def test_a_torn_trailing_record_is_not_a_decision(self):
        self.log.append(self.decision(1, session="a", transaction="t"))
        with open(self.path, "ab") as stream:
            stream.write(b'{"format":"memt-decision-v1","epoch":0,"sequ')
        self.assertEqual(len(DecisionLog(self.path).entries()), 1)
        self.assertEqual(DecisionLog(self.path).tail_sequence(), 1)

    def test_a_gap_or_a_corrupted_record_is_rejected(self):
        first = self.decision(1, session="a", transaction="t")
        self.log.append(first)
        # A structurally valid record with a hole in the sequence is still
        # unreplayable: recovery could not tell what decision it missed.
        gap = self.decision(3, session="a", transaction="t")
        with open(self.path, "ab") as stream:
            stream.write(gap.line())
        with self.assertRaisesRegex(DecisionLogError, "breaks the journal"):
            DecisionLog(self.path).entries()

        corrupted = self.decision(2, session="a", transaction="t")
        self.path.write_bytes(
            first.line() + corrupted.line().replace(b'"publish"', b'"publisX"')
        )
        with self.assertRaisesRegex(DecisionLogError, "Invalid decision record"):
            DecisionLog(self.path).entries()


class DecideTests(unittest.TestCase):
    @staticmethod
    def agreement(log):
        agreement = RankAgreement(log=log)
        agreement.size = 2
        return agreement

    def test_rank_zero_journals_before_the_release_barrier(self):
        with tempfile.TemporaryDirectory() as directory:
            log = DecisionLog(Path(directory) / "tp-0.jsonl")
            agreement = self.agreement(log)
            barriers = []

            def gather(output, vote, group=None):
                output[:] = [vote, vote]

            with (
                patch("torch.distributed.all_gather_object", gather),
                patch(
                    "torch.distributed.barrier",
                    lambda group=None: barriers.append(len(log.entries())),
                ),
                patch("torch.distributed.get_rank", lambda group=None: 0),
            ):
                decision = agreement.decide(
                    "publish", session="a", transaction="t", payload={"receipts": []}
                )
            self.assertEqual(log.entries(), [decision])
            self.assertEqual(decision.sequence, 1)
            self.assertEqual(barriers, [1])
            self.assertEqual(agreement.sequence, 1)

    def test_divergent_proposals_never_reach_the_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            log = DecisionLog(Path(directory) / "tp-0.jsonl")
            agreement = self.agreement(log)

            def gather(output, vote, group=None):
                output[:] = [vote, {**vote, "session": "other"}]

            with patch("torch.distributed.all_gather_object", gather):
                with self.assertRaises(WorkerGroupLost):
                    agreement.decide("publish", session="a", transaction="t")
            self.assertEqual(log.entries(), [])
            self.assertTrue(agreement.failed)

    def test_recovery_refuses_a_journal_shorter_than_applied_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            agreement = self.agreement(DecisionLog(Path(directory) / "tp-0.jsonl"))
            agreement.sequence = 2
            with self.assertRaises(WorkerGroupLost):
                agreement.begin_recovery()
            self.assertFalse(agreement.recovering)


class SupervisorRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.log = DecisionLog(self.root / "tp-0.jsonl")

    def tearDown(self):
        self.directory.cleanup()

    def runtime(self):
        return MemoryRuntime(pool(), ranks=RankAgreement())

    def publish_candidate(self, runtime):
        sessions = runtime.worker_sessions
        sessions.create("a", incarnation="inc-1")
        sessions.begin("a", "t")
        rid = "memt|a|commit:1|c1"
        sessions.prepare(rid, "t")
        runtime.begin(batch([rid]))
        for layer in runtime.pool.storage:
            runtime.run_layer(layer, torch.ones(1, 2), torch.empty(1, 2), Compute())
        runtime.finish(True)
        sessions.fence("a")
        return sessions.transactions["a"].candidate

    def restore(self):
        return Restore(
            "a",
            "inc-2",
            "confirmed.safetensors",
            {"directory": str(self.root), "identity": IDENTITY},
        )

    def test_recovery_restores_snapshot_contents_and_replays_the_decision(self):
        runtime = self.runtime()
        sessions = runtime.worker_sessions
        candidate = self.publish_candidate(runtime)
        export_state(
            sessions.states,
            candidate,
            "confirmed.safetensors",
            directory=str(self.root),
            identity=IDENTITY,
        )
        record = sessions.states.resolve(candidate)
        expected = content(runtime.pool, record.physical.slot_id)
        runtime.close()

        self.log.append(
            Decision(
                epoch=0,
                sequence=1,
                phase="create",
                session="a",
                payload={"incarnation": "inc-1"},
            )
        )
        self.log.append(
            Decision(
                epoch=0,
                sequence=2,
                phase="publish",
                session="a",
                transaction="t",
                payload={"base_handle": 0, "base_version": 0, "receipts": [["c1", "applied"]]},
            )
        )
        recovered = self.runtime()
        replayed = RankSupervisor(recovered, log=self.log).recover([self.restore()])
        self.assertEqual(replayed, [["a", "t", str(TransactionStatus.PUBLISHED)]])

        sessions = recovered.worker_sessions
        self.assertEqual(sessions.latest["a"]["transaction"], "t")
        self.assertEqual(sessions.latest["a"]["receipts"], {"c1": "applied"})
        record = sessions.states.resolve(sessions.sessions["a"])
        actual = content(recovered.pool, record.physical.slot_id)
        for layer, tensor in expected.items():
            torch.testing.assert_close(actual[layer], tensor, rtol=0, atol=0)
        # The fenced incarnation can neither re-enter an existing session nor
        # be reused by a create that follows the recovery.
        with self.assertRaisesRegex(SessionError, "Stale session incarnation"):
            sessions.validate_incarnation("a", "inc-1")
        with self.assertRaisesRegex(SessionError, "Stale session incarnation"):
            sessions.create("a", incarnation="inc-1")
        sessions.reset("a", close=True)
        with self.assertRaises(StaleSessionError) as stale:
            sessions.validate_incarnation("a", "inc-1")
        self.assertIn("Stale session incarnation", str(stale.exception))
        # A fenced incarnation must read as "gone" to the service, which drops
        # its tokenizer entry instead of retrying a fence that cannot succeed.
        self.assertIsInstance(stale.exception, UnknownSessionError)
        recovered.close()
        self.assertEqual(recovered.pool.free_slots, recovered.pool.capacity)

    def test_snapshot_base_sequence_skips_already_confirmed_decisions(self):
        runtime = self.runtime()
        candidate = self.publish_candidate(runtime)
        export_state(
            runtime.worker_sessions.states,
            candidate,
            "confirmed.safetensors",
            directory=str(self.root),
            identity=IDENTITY,
        )
        runtime.close()
        self.log.append(
            Decision(
                epoch=0,
                sequence=1,
                phase="publish",
                session="a",
                transaction="covered",
                payload={"receipts": []},
            )
        )
        recovered = self.runtime()
        restore = self.restore()
        restore = Restore(
            restore.session, restore.incarnation, restore.snapshot, restore.options,
            base_sequence=1,
        )
        self.assertEqual(
            RankSupervisor(recovered, log=self.log).recover([restore]), []
        )
        recovered.close()

    def test_two_publications_of_one_transaction_are_corrupt(self):
        runtime = self.runtime()
        candidate = self.publish_candidate(runtime)
        export_state(
            runtime.worker_sessions.states,
            candidate,
            "confirmed.safetensors",
            directory=str(self.root),
            identity=IDENTITY,
        )
        runtime.close()
        for sequence in (1, 2):
            self.log.append(
                Decision(
                    epoch=0,
                    sequence=sequence,
                    phase="publish",
                    session="a",
                    transaction="t",
                    payload={"receipts": []},
                )
            )
        recovered = self.runtime()
        with self.assertRaises(DecisionLogError):
            RankSupervisor(recovered, log=self.log).recover([self.restore()])
        self.assertFalse(recovered.ranks.recovering)
        recovered.close()
