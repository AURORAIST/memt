# 定义会话相关异常，以及事务和提交回执的状态枚举，供两端使用。

"""Session lifecycle errors and acknowledgement states shared with clients."""

from enum import StrEnum


class SessionError(RuntimeError):
    """An operation conflicts with the current session lifecycle."""


class CapacityError(SessionError):
    """The configured session or commit capacity is exhausted."""


class UnknownSessionError(SessionError):
    """The addressed session does not exist.

    Separate from SessionError because recovery branches on it: a reply lost
    for a session the worker never had means the entry is safe to drop, while
    every other SessionError describes a session that still exists and must be
    kept. The control channel maps unknown worker errors onto SessionError, so
    the two are only distinguishable by class.
    """


class StaleSessionError(UnknownSessionError):
    """The addressed incarnation was fenced by an earlier group epoch.

    Deriving from UnknownSessionError is deliberate: the worker holds no state
    for that incarnation, so the service reacts exactly as for an absent
    session -- it drops the tokenizer entry instead of retrying a fence that
    can never succeed.
    """


class GroupRecovering(SessionError):
    """The attention TP group is rebuilding; the caller should retry.

    Distinct from ``WorkerGroupLost`` (a plain RuntimeError): that one means the
    process group is gone and serving must restart it, while this one reports a
    live group replaying its decision journal. Control replies therefore carry
    it as a retryable session error instead of a transport failure.
    """


class ReceiptStatus(StrEnum):
    PENDING = "pending"
    APPLIED = "applied"
    ABORTED = "aborted"


class TransactionStatus(StrEnum):
    IDLE = "idle"
    OPEN = "open"
    PUBLISHED = "published"
    ABORTED = "aborted"
