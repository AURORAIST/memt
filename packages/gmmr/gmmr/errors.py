class GMMRError(Exception):
    """Base exception for the GMMR reference runtime."""


class ObjectNotFound(GMMRError):
    pass


class ManifestNotFound(GMMRError):
    pass


class PageVersionNotFound(GMMRError):
    pass


class ReplicaNotFound(GMMRError):
    pass


class DataUnavailable(GMMRError):
    pass


class DataCorruption(GMMRError):
    pass


class SnapshotClosed(GMMRError):
    pass


class SnapshotObjectMismatch(GMMRError):
    pass


class RuntimeClosed(GMMRError):
    pass


class RuntimeCloseError(GMMRError, RuntimeError):
    """Runtime still owns active resources and refuses to close.

    Also a ``RuntimeError`` so callers that guarded ``close()`` with the
    pre-1.2 exception type keep working.
    """

    def __init__(self, blockers):
        self.blockers = tuple(blockers)
        super().__init__("cannot close Runtime: " + "; ".join(self.blockers))


class ResourceBudgetExceeded(GMMRError):
    """A managed operation cannot fit its configured resource budget."""


class TransactionConflict(GMMRError):
    """Published root changed after this transaction began."""


class StorageInUse(GMMRError):
    """A durable storage directory is already owned by another process."""


class StorageFailure(GMMRError):
    """A durable write or checkpoint could not be completed."""


class GroupConflict(GMMRError):
    """A group member baseline changed, or one object was written twice."""


class GroupNotFound(GMMRError):
    """No GroupRecord exists for the requested group id."""


class GroupBoundObjectError(GMMRError):
    """An object bound to a Group must be written through that Group."""


class AdapterLoadError(GMMRError):
    """An adapter entry point could not be resolved or imported."""


class AdapterContractError(GMMRError):
    """An adapter violates the declared SPI contract."""



class DevicePoolError(GMMRError):
    """Base exception for DevicePool allocation and access failures."""


class DeviceOutOfMemory(DevicePoolError):
    def __init__(self, requested_bytes: int, free_bytes: int, largest_free_block: int):
        self.requested_bytes = requested_bytes
        self.free_bytes = free_bytes
        self.largest_free_block = largest_free_block
        super().__init__(
            f"DevicePool cannot allocate {requested_bytes} bytes: "
            f"{free_bytes} bytes free, largest contiguous block "
            f"is {largest_free_block} bytes"
        )


class DeviceBufferReleased(DevicePoolError):
    pass


class DevicePoolBusy(DevicePoolError):
    pass


class DevicePoolClosed(DevicePoolError):
    pass


class DeviceBufferLeased(DevicePoolError):
    """Synchronous buffer access is forbidden while a DeviceLease is active."""


class DeviceLeaseClosed(DevicePoolError):
    """A closed DeviceLease cannot submit or access more work."""


class DeviceEventError(DevicePoolError):
    """A device completion event could not be queried or synchronized safely."""


class PageResidencyBusy(DevicePoolError):
    """A device Page cannot be evicted or closed while it is in use."""


class PageResidencyClosed(DevicePoolError):
    """The PageResidencyManager has been closed."""


class StreamingError(GMMRError):
    """Base error for bounded sequential matrix execution."""


class StreamingPlanError(StreamingError, ValueError):
    """An operation cannot fit its per-tile working set in configured budgets."""


class StreamingExecutionError(StreamingError):
    """A streaming tile failed; the destination transaction is rolled back."""
