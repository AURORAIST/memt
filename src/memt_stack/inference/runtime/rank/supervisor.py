# 组级故障恢复：推进 epoch、丢弃本地会话、载入已确认快照并按决策日志重放。

"""Rebuild a worker group after a lost agreement.

Recovery advances the group epoch, discards every worker-local session, restores
the operator-confirmed snapshot for each surviving session, and replays the
decision journal. An entry that was fsynced is applied exactly once; work that
was never journaled is dropped, which is safe because no client received a
reply for it before the group lost agreement.

The confirmed snapshot must be the payload of every replayed publication: the
journal restores logical bookkeeping (which transaction was published, with
which receipts), never memory contents. The client-driven export-then-publish
flow already exports the candidate that the publication then adopts.
"""

from dataclasses import dataclass, field

from memt_stack.inference.protocol import SessionError, TransactionStatus
from memt_stack.inference.runtime.rank.recovery import import_replica_snapshot
from memt_stack.inference.runtime.state.decisions import DecisionLogError


@dataclass(frozen=True, slots=True)
class Restore:
    """One confirmed snapshot and the fresh incarnation that adopts it."""

    session: str
    incarnation: object
    snapshot: str
    # Options accepted by the snapshot loader (directory, identity, codec).
    options: dict = field(default_factory=dict)
    # Decisions at or below this sequence are already reflected in the snapshot.
    base_sequence: int = 0


class RankSupervisor:
    def __init__(self, runtime, *, log=None):
        self.runtime = runtime
        self.log = log if log is not None else runtime.ranks.log

    @property
    def recovering(self):
        return self.runtime.ranks.recovering

    def recover(self, restores):
        """Collectively replace every session with its confirmed snapshot.

        Returns the journal entries that were replayed, each as
        ``[session, transaction, status]``. The caller runs this in a live group
        (a restarted one, or the same processes after a divergence).
        """
        runtime = self.runtime
        ranks = runtime.ranks
        sessions = runtime.worker_sessions
        if runtime.plan is not None or runtime._write_operations:
            raise SessionError("Cannot recover a worker group during a model forward")
        for restore in restores:
            if not restore.session or not restore.snapshot:
                raise ValueError("Every restore requires a session and a snapshot")
        ranks.begin_recovery()
        try:
            ranks.run("recovery teardown", self._teardown, mutating=True)
            for restore in restores:
                transaction = f"recovery-{ranks.epoch}-{restore.session}"
                ranks.run(
                    "recovery create",
                    lambda: sessions.create(
                        restore.session, incarnation=restore.incarnation
                    ),
                    mutating=True,
                )
                ranks.run(
                    "recovery begin",
                    lambda: sessions.begin(restore.session, transaction),
                    mutating=True,
                )
                handle = ranks.run(
                    "recovery candidate",
                    lambda: sessions.transactions[restore.session].candidate,
                )
                import_replica_snapshot(
                    runtime, handle, restore.snapshot, restore.options
                )
                ranks.run(
                    "recovery publish",
                    lambda: sessions.publish(restore.session, transaction),
                    mutating=True,
                )
            replayed = ranks.run(
                "recovery replay",
                lambda: self._replay(restores),
                signature=lambda value: value,
                mutating=True,
            )
            ranks.finish_recovery()
            return replayed
        except BaseException:
            ranks.abort_recovery()
            raise

    def _teardown(self):
        runtime = self.runtime
        sessions = runtime.worker_sessions
        runtime.residency.drain()
        if runtime.kv_sessions:
            raise SessionError("Native KV must be fenced before worker group recovery")
        # Fence first: a create that reuses a retired incarnation is rejected.
        sessions.fence_incarnations()
        for session in tuple(sessions.sessions):
            sessions.reset(session, close=True)
        sessions.states.reclaimer.poll(raise_errors=True)
        if sessions.sessions or sessions.transactions or sessions.requests:
            raise SessionError("Worker group recovery left live session state")

    def _replay(self, restores):
        """Apply decided publications/aborts that the snapshots predate."""
        if self.log is None:
            return []
        sessions = self.runtime.worker_sessions
        bases = {item.session: item.base_sequence for item in restores}
        self._retire_old_incarnations(bases)
        applied, published = [], {}
        for decision in self.log.entries():
            if decision.session not in bases:
                continue
            if decision.sequence <= bases[decision.session]:
                continue
            if decision.phase == "publish":
                key = (decision.session, decision.transaction)
                if key in published:
                    raise DecisionLogError(
                        f"Transaction {decision.transaction} of session "
                        f"{decision.session} was published twice"
                    )
                published[key] = decision.sequence
                status = TransactionStatus.PUBLISHED
            elif decision.phase == "abort":
                status = TransactionStatus.ABORTED
            else:
                continue
            sessions.latest[decision.session] = {
                "transaction": decision.transaction,
                "status": status,
                "receipts": dict(decision.payload.get("receipts", ())),
            }
            applied.append([decision.session, decision.transaction, str(status)])
        return applied

    def _retire_old_incarnations(self, bases):
        """Fence every incarnation the journal recorded under an older epoch."""
        sessions = self.runtime.worker_sessions
        epoch = self.runtime.ranks.epoch
        for decision in self.log.entries():
            if decision.phase != "create" or decision.epoch >= epoch:
                continue
            incarnation = decision.payload.get("incarnation")
            if decision.session in bases and incarnation is not None:
                sessions.retired_incarnations.setdefault(
                    decision.session, set()
                ).add(incarnation)
