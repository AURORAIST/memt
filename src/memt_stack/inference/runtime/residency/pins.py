"""Execution pins stay owned until GPU completion is positively confirmed."""

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.residency.types import ResidencyLease

UNCONFIRMED_RESIDENCY = {}


class ResidencyPins:
    def __init__(self, pool):
        self.pool = pool
        self._active: dict[int, ResidencyLease] = {}
        self._releases: dict[int, object] = {}
        self._next_id = 0
        self._identity = object()

    @property
    def active(self):
        """Currently granted leases, for metrics and diagnostics."""
        return tuple(self._active.values())

    def pinned(self, handle):
        return any(
            state.handle == handle
            for lease in self._active.values()
            for state in lease.states
        )

    def compatible(self, requests):
        for request in requests:
            for lease in self._active.values():
                for state in lease.states:
                    if state.handle == request.handle and (
                        request.write or state.write
                    ):
                        return False
        return True

    def acquire(self, states, *, graph=False):
        owner = object()
        lease = ResidencyLease(self._next_id, owner, tuple(states), graph)
        acquired = []
        try:
            for state in lease.states:
                self.pool.pin_slot(state.physical, owner)
                acquired.append(state)
            self._active[lease.lease_id] = lease
        except BaseException:
            for state in acquired:
                self.pool.unpin_slot(state.physical, owner)
            raise
        self._next_id += 1
        return lease

    def _require(self, lease):
        if self._active.get(lease.lease_id) is not lease:
            raise SessionError("Unknown or released residency lease")

    def validate_active(self, lease):
        self._require(lease)
        if lease.lease_id in self._releases:
            raise SessionError("GPU execution lease already awaits completion")

    def cancel(self, lease):
        """Only before execution; no GPU access may have been launched."""
        self._require(lease)
        if lease.lease_id in self._releases:
            raise SessionError("Residency lease already awaits completion")
        self._unpin(lease)

    def release(self, lease, event):
        self._require(lease)
        if event is None or lease.lease_id in self._releases:
            raise SessionError("Residency release requires one completion event")
        self._releases[lease.lease_id] = event
        self.poll()

    def _unpin(self, lease):
        for state in lease.states:
            self.pool.validate_slot(state.physical)
        for state in lease.states:
            self.pool.unpin_slot(state.physical, lease.owner)
        self._releases.pop(lease.lease_id, None)
        del self._active[lease.lease_id]

    def poll(self):
        for key, event in tuple(self._releases.items()):
            # A query failure leaves the pin and event owned, never reusable.
            if event.query():
                self._unpin(self._active[key])

    def wait_one(self):
        if not self._releases:
            return False
        key, event = next(iter(self._releases.items()))
        event.synchronize()
        self._unpin(self._active[key])
        self.poll()
        return True

    def drain(self):
        while self.wait_one():
            pass
        if self._active:
            raise SessionError("Execution leases have not been released")

    def __del__(self):
        if getattr(self, "_active", None):
            try:
                self.drain()
            except BaseException:
                # Never free GPU buffers when outstanding execution cannot be
                # proven complete, even if a caller abandons its manager.
                UNCONFIRMED_RESIDENCY[self._identity] = (
                    self.pool,
                    tuple(self._active.values()),
                    tuple(self._releases.values()),
                )
