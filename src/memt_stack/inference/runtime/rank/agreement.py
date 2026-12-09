"""Coordinate memory state within the attention TP group that owns a session."""

import torch.distributed as dist

from memt_stack.inference.protocol import (
    CapacityError,
    GroupRecovering,
    SessionError,
    StaleSessionError,
    UnknownSessionError,
)
from memt_stack.inference.runtime.state.decisions import Decision


class WorkerGroupLost(RuntimeError):
    """Serving must restart the group and restore a confirmed snapshot."""


class RankAgreement:
    """Collective agreement, durable decisions and the group epoch fence.

    ``failed`` reports a lost group that serving must restart. ``recovering``
    reports a live group that is rebuilding in place; client work is fenced
    with a retryable ``GroupRecovering`` until ``finish_recovery`` succeeds.
    """

    def __init__(self, group=None, *, log=None):
        self.group = group
        self.size = 1 if group is None else dist.get_world_size(group)
        self.failed = False
        self.recovering = False
        self.epoch = 0
        self.log = log
        self.sequence = 0

    def _lost(self, phase):
        self.failed = True
        return WorkerGroupLost(
            f"Worker group lost agreement during {phase}; restart the group "
            "and load the last confirmed snapshot into a new session"
        )

    def ensure_ready(self, phase):
        """Fence client work while the group is lost or rebuilding."""
        if self.recovering:
            raise GroupRecovering(
                f"Worker group is recovering during {phase}; retry after recovery"
            )
        if self.failed:
            raise self._lost(phase)

    def decide(self, phase, *, session=None, transaction=None, payload=None):
        """Durably record a decision before any rank applies its side effects.

        Callers must have agreed on the inputs already (they come from an agreed
        phase signature). Every rank gathers the same proposal, rank 0 alone
        appends it and fsyncs, and a barrier releases the group only afterwards.
        A decision a rank applies is therefore always on disk.
        """
        if self.size == 1 or self.log is None:
            return None
        if self.recovering:
            raise GroupRecovering(
                f"Worker group is recovering during {phase}; retry after recovery"
            )
        if self.failed:
            raise self._lost(phase)
        proposal = {
            "epoch": self.epoch,
            "phase": phase,
            "session": session,
            "transaction": transaction,
            "payload": payload or {},
        }
        proposals = [None] * self.size
        try:
            dist.all_gather_object(proposals, proposal, group=self.group)
        except Exception as error:
            raise self._lost(phase) from error
        if any(item != proposal for item in proposals):
            raise self._lost(phase)
        decision = Decision(
            epoch=self.epoch,
            sequence=self.sequence + 1,
            phase=phase,
            session=session,
            transaction=transaction,
            payload=payload or {},
        )
        if dist.get_rank(self.group) == 0:
            try:
                self.log.append(decision)
            except Exception as error:
                raise self._lost(phase) from error
        try:
            dist.barrier(group=self.group)
        except Exception as error:
            raise self._lost(phase) from error
        self.sequence = decision.sequence
        return decision

    def begin_recovery(self, epoch=None):
        """Enter RECOVERING under a new epoch and resync the journal sequence.

        Every rank applied only decisions that rank 0 had already fsynced, so a
        journal shorter than the local sequence proves the decision log lost an
        entry and no replay can be trusted.
        """
        tail = 0 if self.log is None else self.log.tail_sequence()
        if tail < self.sequence:
            self.recovering = False
            raise self._lost("recovery")
        self.failed = False
        self.recovering = True
        self.epoch = self.epoch + 1 if epoch is None else epoch
        self.sequence = tail

    def finish_recovery(self):
        self.recovering = False
        self.failed = False

    def abort_recovery(self):
        self.recovering = False
        self.failed = True

    def run(
        self,
        phase,
        operation,
        *,
        signature=lambda result: None,
        mutating=False,
        decided=False,
        rollback=None,
        unchanged=None,
    ):
        """Agree on local preparation before entering the next execution phase."""
        if self.failed:
            raise self._lost(phase)
        if self.size == 1:
            return operation()
        local_error = None
        try:
            result = operation()
            vote = (phase, None, signature(result), False)
        except WorkerGroupLost:
            raise
        except Exception as error:
            local_error = error
            safe_rejection = False
            if unchanged is not None and isinstance(error, (SessionError, ValueError)):
                try:
                    safe_rejection = bool(unchanged())
                except Exception:
                    pass
            vote = (phase, (type(error).__name__, str(error)), None, safe_rejection)

        votes = [None] * self.size
        try:
            dist.all_gather_object(votes, vote, group=self.group)
        except Exception as error:
            raise self._lost(phase) from error
        if any(item[0] != phase for item in votes):
            raise self._lost(phase)
        errors = [item[1] for item in votes if item[1] is not None]
        if errors:
            if rollback is not None:
                # Compensation is never journaled: recovery rebuilds from a
                # confirmed snapshot, so an unjournaled rollback only has to
                # restore the local group before the phase is abandoned.
                self.run("rollback " + phase, rollback, decided=True)
                mutating = False
            rejected_without_change = len(errors) == self.size and all(
                item[3] and item[1] == errors[0] for item in votes
            )
            if decided or (mutating and not rejected_without_change):
                raise self._lost(phase) from local_error
            kind, message = errors[0]
            if kind == "UnknownSessionError" and (
                len(errors) != self.size or any(e[0] != kind for e in errors)
            ):
                raise self._lost(phase) from local_error
            error_cls = {
                "CapacityError": CapacityError,
                "GroupRecovering": GroupRecovering,
                "ResidencyNotReady": CapacityError,
                "StaleSessionError": StaleSessionError,
                "UnknownSessionError": UnknownSessionError,
                "ValueError": ValueError,
            }.get(kind, SessionError)
            raise error_cls(f"{phase} rejected by worker: {message}") from local_error
        if any(item[2] != votes[0][2] for item in votes):
            if rollback is not None:
                self.run("rollback " + phase, rollback, decided=True)
                mutating = False
            if mutating:
                raise self._lost(phase)
            raise SessionError(f"Worker metadata differs during {phase}")
        return result
