# 服务端会话镜像：租约、上下文与查询状态。

"""Tokenizer-side session mirror."""

from dataclasses import dataclass, field
from uuid import uuid4

from memt_stack.inference.protocol import PrefixDigest


@dataclass
class Session:
    rank: int
    incarnation: str = field(default_factory=lambda: uuid4().hex)
    user_id: str | None = None
    control_lease: str | None = None
    control_degraded: bool = False
    token: str | None = None
    expires: float = 0
    busy: bool = False
    uncertain: bool = False
    retain_kv: bool = False
    memory_read: bool = True
    context_ids: list = field(default_factory=list)
    # Rolling digest of ``context_ids``, so a delta request is validated in
    # O(new tokens) rather than by re-hashing the prefix.
    context_digest: PrefixDigest | None = None
    # Whether the native session already holds ``context_ids``. A restored or
    # just-created native session starts empty even when the prefix is known.
    kv_primed: bool = False
    pending_input: list = field(default_factory=list)
    active_query: str | None = None
    active_internal: str | None = None
    last_query: str | None = None
    cancelled_query: str | None = None
    uncertain_admission: str | None = None
