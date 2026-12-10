"""State agent failures."""


class AgentError(RuntimeError):
    """The control plane or the local backend rejected an operation."""

    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


class ControlPlaneUnavailable(AgentError):
    """The control plane could not be reached or failed internally."""
