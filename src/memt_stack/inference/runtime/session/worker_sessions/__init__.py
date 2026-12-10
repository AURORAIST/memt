# 工作会话组合根：把生命周期、请求绑定与发布能力组装为一个对象。

"""WorkerSessions composition root."""

from memt_stack.inference.runtime.session.worker_sessions.lifecycle import (
    SessionLifecycleMixin,
)
from memt_stack.inference.runtime.session.worker_sessions.publish import PublishMixin
from memt_stack.inference.runtime.session.worker_sessions.requests import (
    RequestBindingMixin,
)
from memt_stack.inference.runtime.session.worker_sessions.types import (
    PreparedRequest,
    Transaction,
)


class WorkerSessions(SessionLifecycleMixin, RequestBindingMixin, PublishMixin):
    pass


__all__ = ["PreparedRequest", "Transaction", "WorkerSessions"]
