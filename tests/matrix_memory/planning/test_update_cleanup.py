import pytest

from memt_stack.matrix_memory import Runtime
from memt_stack.matrix_memory.planning.update.update_runtime import _managed_owners


class OwnerTransaction:
    _closed = False

    def __init__(self):
        self.attempts = 0

    def rollback(self):
        self.attempts += 1
        if self.attempts == 1:
            raise RuntimeError("injected rollback failure")
        self._closed = True


class OwnerSnapshot:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_failed_update_retains_transaction_and_inputs():
    with Runtime.open(device="cpu") as rt:
        tx = OwnerTransaction()
        snapshot = OwnerSnapshot()
        with pytest.raises(ValueError, match="kernel failure"):
            with rt._execution_lock, _managed_owners(rt) as owner:
                owner.tx = tx
                owner.snapshots.append(snapshot)
                raise ValueError("kernel failure")
        assert rt.pending_update_cleanup_count == 1
        assert not snapshot.closed
        assert not tx._closed
        assert rt.retry_update_cleanup() == ()
        assert tx._closed and snapshot.closed
        assert tx.attempts == 2
        assert rt.pending_update_cleanup_count == 0


def test_cleanup_retry_does_not_rollback_closed_transaction():
    with Runtime.open(device="cpu") as rt:
        tx = OwnerTransaction()
        tx._closed = True

        class FlakySnapshot(OwnerSnapshot):
            def close(self):
                if not getattr(self, "attempted", False):
                    self.attempted = True
                    raise RuntimeError("injected close failure")
                super().close()

        snapshot = FlakySnapshot()
        with pytest.raises(ValueError, match="original failure"):
            with rt._execution_lock, _managed_owners(rt) as owner:
                owner.tx = tx
                owner.snapshots.append(snapshot)
                raise ValueError("original failure")
        assert rt.pending_update_cleanup_count == 1
        assert rt.retry_update_cleanup() == ()
        assert snapshot.closed
        assert tx.attempts == 0
        assert rt.pending_update_cleanup_count == 0
