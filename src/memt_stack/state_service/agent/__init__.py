"""同进程状态 Agent 的参考实现。

Agent 与推理 worker 同进程，负责本机状态操作；控制面只接收元数据与命令。
本模块不导入 torch/SGLang，真正的池适配通过 ``StateBackend`` 注入。
"""

from .agent import StateAgent
from .backend import StateBackend
from .client import ControlPlaneClient
from .errors import AgentError
from .memory_backend import InMemoryBackend

__all__ = [
    "AgentError",
    "ControlPlaneClient",
    "InMemoryBackend",
    "StateAgent",
    "StateBackend",
]
