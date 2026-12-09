# 追加写入并落盘的决策日志：恢复期据此判断哪些决策已经生效。

"""Durable, append-only journal of decisions taken by an attention TP group.

A decision is appended by one writer and fsynced *before* any rank applies its
side effects. That ordering is what makes replay safe: every complete line
describes something the group had already committed to, while a torn trailing
line can only describe a decision no client was ever told about.

The journal is deliberately dumb storage. It does not know how a decision is
applied; ``RankSupervisor`` maps entries onto the session registry.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DECISION_FORMAT = "memt-decision-v1"


class DecisionLogError(RuntimeError):
    """The journal cannot be trusted; the group must not replay it."""


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class Decision:
    """One logical decision with a group-wide, gap-free sequence number."""

    epoch: int
    sequence: int
    phase: str
    session: str | None = None
    transaction: str | None = None
    payload: dict = field(default_factory=dict)

    def body(self):
        return {
            "format": DECISION_FORMAT,
            "epoch": self.epoch,
            "sequence": self.sequence,
            "phase": self.phase,
            "session": self.session,
            "transaction": self.transaction,
            "payload": self.payload,
        }

    @property
    def digest(self):
        return hashlib.sha256(_encode(self.body())).hexdigest()

    def line(self):
        return _encode({**self.body(), "digest": self.digest}) + b"\n"

    @classmethod
    def parse(cls, line):
        value = json.loads(line)
        if not isinstance(value, dict) or value.get("format") != DECISION_FORMAT:
            raise ValueError("Not a MemT decision record")
        digest = value.pop("digest", None)
        epoch, sequence = value.get("epoch"), value.get("sequence")
        phase = value.get("phase")
        if type(epoch) is not int or type(sequence) is not int or sequence < 1:
            raise ValueError("Decision epoch/sequence must be positive integers")
        if not isinstance(phase, str) or not phase:
            raise ValueError("Decision phase must be a nonempty string")
        payload = value.get("payload") or {}
        if not isinstance(payload, dict):
            raise ValueError("Decision payload must be an object")
        decision = cls(
            epoch=epoch,
            sequence=sequence,
            phase=phase,
            session=value.get("session"),
            transaction=value.get("transaction"),
            payload=payload,
        )
        if digest != decision.digest:
            raise ValueError("Decision digest does not match its contents")
        return decision


class DecisionLog:
    """One file, one writer, many readers; entries are gap-free from sequence 1.

    A single append is one ``write`` of a whole line followed by ``fsync``.
    Readers drop a trailing fragment without a newline: that prefix can only be
    a crash during append, before the writer ever released the decision.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._tail_sequence = None

    def entries(self):
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return []
        decisions = []
        lines = data.split(b"\n")
        # Drop the final element: either the newline of the last complete
        # record or a fragment from a crash during append. That fragment was
        # never fsynced as a decision, so no rank applied it on behalf of a
        # client that could still be waiting for a reply.
        lines.pop()
        for index, line in enumerate(lines):
            if not line:
                raise DecisionLogError(f"Empty decision record at line {index + 1}")
            try:
                decisions.append(Decision.parse(line))
            except (ValueError, KeyError, TypeError) as error:
                raise DecisionLogError(
                    f"Invalid decision record at line {index + 1}: {error}"
                ) from error
        self._verify(decisions)
        return decisions

    @staticmethod
    def _verify(decisions):
        epoch = 0
        for index, decision in enumerate(decisions, start=1):
            if decision.sequence != index:
                raise DecisionLogError(
                    f"Decision sequence {decision.sequence} breaks the journal at "
                    f"position {index}"
                )
            if decision.epoch < epoch:
                raise DecisionLogError(
                    f"Decision epoch {decision.epoch} regresses from {epoch}"
                )
            epoch = decision.epoch

    def tail_sequence(self):
        if self._tail_sequence is None:
            entries = self.entries()
            self._tail_sequence = entries[-1].sequence if entries else 0
        return self._tail_sequence

    def append(self, decision):
        """Durably append exactly the next decision, then return after fsync."""
        expected = self.tail_sequence() + 1
        if decision.sequence != expected:
            raise DecisionLogError(
                f"Decision sequence {decision.sequence} must follow {expected - 1}"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            self.path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600
        )
        try:
            pending = memoryview(decision.line())
            while pending:
                written = os.write(descriptor, pending)
                pending = pending[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self._tail_sequence = decision.sequence
