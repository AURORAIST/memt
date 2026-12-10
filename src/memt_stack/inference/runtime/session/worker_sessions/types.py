# 工作会话的数据结构：事务与预置请求。

"""Worker-session data types."""

from dataclasses import dataclass, field

from memt_stack.inference.protocol import MemoryRequest
from memt_stack.inference.runtime.state.types import StateHandle


@dataclass
class Transaction:
    id: str
    candidate: StateHandle
    base_published: StateHandle
    base_version: int
    receipts: dict = field(default_factory=dict)
    receipt_lengths: dict = field(default_factory=dict)
    base_generation: int = 0
    state: str = "OPEN"


@dataclass
class PreparedRequest:
    request: MemoryRequest
    state_handle: StateHandle  # Query: Published. Commit: private Candidate.
    complete: bool = False
    receipt: str | None = None
    incarnation: str | int | None = None
