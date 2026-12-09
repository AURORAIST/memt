# 会话与请求生命周期：请求绑定、提交回执、候选状态发布与逐次前向计划。
# 本包不执行模型，也不管理物理驻留。

"""Worker-session lifecycle, transactions and per-forward planning.

- ``worker_sessions``: request binding, commit receipts and handle swaps.
- ``prepared``: immutable per-forward token rows and slot metadata.
- ``plan``: maps an SGLang batch onto MemT request rows.
- ``kv``: ownership of the native streaming KV paired with a session.
"""

from memt_stack.inference.runtime.session.plan import Sample, StepPlan
from memt_stack.inference.runtime.session.prepared import (
    PreparedGroup,
    ResolvedStateBinding,
    prepare_group,
)
from memt_stack.inference.runtime.session.worker_sessions import (
    PreparedRequest,
    Transaction,
    WorkerSessions,
)

__all__ = [
    "PreparedGroup",
    "PreparedRequest",
    "ResolvedStateBinding",
    "Sample",
    "StepPlan",
    "Transaction",
    "WorkerSessions",
    "prepare_group",
]
