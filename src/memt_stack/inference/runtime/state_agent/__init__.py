"""Same-process state agent: control-plane metadata around the local data plane.

State bytes never leave the inference node. The control plane only sees session,
lease and transaction metadata plus resident-byte reports.
"""

from .agent import StateAgent
from .backend import StateBackend
from .config import (
    API_KEY_ENV,
    MODE_ENV,
    NODE_ENV,
    URL_ENV,
    state_mode,
)
from .control_client import ControlPlaneClient
from .errors import AgentError, ControlPlaneUnavailable
from .worker_backend import WorkerSessionsBackend

__all__ = [
    "API_KEY_ENV",
    "MODE_ENV",
    "NODE_ENV",
    "URL_ENV",
    "AgentError",
    "ControlPlaneClient",
    "ControlPlaneUnavailable",
    "StateAgent",
    "StateBackend",
    "WorkerSessionsBackend",
    "state_mode",
]
