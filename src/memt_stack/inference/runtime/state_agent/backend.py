"""Local data-plane operations implemented by the MemT runtime."""

from typing import Protocol


class StateBackend(Protocol):
    """Local data-plane operations implemented by the MemT runtime."""

    def pin(self, session_id, version):
        """Admit local state and return a backend handle."""

    def unpin(self, handle):
        """Release the local admission."""

    def prepare_commit(self, session_id, transaction_id):
        """Verify the Candidate is ready for publication."""

    def abort_commit(self, session_id, transaction_id):
        """Discard an unpublished Candidate."""

    def prefetch(self, session_id, version):
        """Warm a cold version before first use."""

    def evict(self, session_id, tier):
        """Move state to the requested tier."""

    def capacity(self):
        """Return local capacity and queue watermarks."""
