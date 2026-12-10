"""A held admission; releasing it returns every byte it charged."""

from types import MappingProxyType


class ResourceTicket:
    """A held admission; releasing it returns every byte it charged."""

    __slots__ = (
        "tenant_id",
        "request_id",
        "session_id",
        "amounts",
        "shared",
        "acquired_at",
        "released",
        "_pool",
    )

    def __init__(self, pool, tenant_id, request_id, session_id, amounts, shared):
        self._pool = pool
        self.tenant_id = tenant_id
        self.request_id = request_id
        self.session_id = session_id
        self.amounts = MappingProxyType(dict(amounts))
        # Historical marginal charge, not the current ownership of shared bytes.
        self.shared = MappingProxyType(dict(shared))
        self.acquired_at = pool.clock()
        self.released = False

    @property
    def nbytes(self):
        return sum(self.amounts.values())

    @property
    def borrowed(self):
        return sum(self.shared.values())

    def release(self):
        self._pool.release(self)
