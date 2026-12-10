"""Matrix-memory runtime (historical name: GMMR, Generic Matrix Memory Runtime).

The module provides algorithm-independent matrix state management, versioned
pages, residency and bounded working-set storage.
"""

import logging

__version__ = "2.0.1"

logging.getLogger(__name__).addHandler(logging.NullHandler())

from .core.budget import ResourceBudget
from .observability.resource_ledger import (
    ResourceCostLedger,
    ResourceEvent,
    ResourceLedgerError,
)
from .core.descriptor import LayoutDescriptor, MatrixDescriptor
from .core.lifecycle import PageLease, PageLifecycleManager
from .core.metadata import Manifest, PageKey, PageMap, PageVersion, SegmentVersion
from .core.region import Region
from .core.runtime import GCReport, MemoryHandle, Runtime, RuntimeStats
from .core.snapshot import Snapshot
from .device.device_events import CompletedDeviceEvent, ManualDeviceEvent, TorchCudaEvent
from .device.device_lease import DeviceLease
from .device.device_pool import (
    BytearrayDeviceBackend,
    DeviceBuffer,
    DevicePool,
    DevicePoolReapReport,
    DevicePoolStats,
    TorchCudaBackend,
)
from .device.residency import (
    DeviceReplicaInfo,
    DeviceResidencyStats,
    PageDeviceLease,
    PageResidencyManager,
)
from .errors import (
    AdapterContractError,
    AdapterLoadError,
    GroupBoundObjectError,
    GroupConflict,
    GroupNotFound,
    ResourceBudgetExceeded,
    RuntimeCloseError,
    StorageFailure,
    StorageInUse,
)
from .storage.durability import RecoveryReport, StorageConfig
from .storage.metadata_store import GroupRecord, GroupStore
from .storage.storage import (
    DiskStore,
    HostStore,
    PageCache,
    PageStore,
    Replica,
    ReplicaCatalog,
    content_checksum,
)

__all__ = [
    "ResourceBudget", "ResourceBudgetExceeded", "RuntimeCloseError",
    "ResourceCostLedger", "ResourceEvent", "ResourceLedgerError",
    "LayoutDescriptor", "MatrixDescriptor", "Manifest", "PageKey",
    "PageMap", "PageVersion", "SegmentVersion", "Region", "MemoryHandle", "Runtime",
    "RuntimeStats", "Snapshot", "HostStore", "DiskStore", "PageCache",
    "PageStore", "Replica", "ReplicaCatalog", "content_checksum",
    "PageLease", "PageLifecycleManager", "GCReport",
    "DevicePool", "DeviceBuffer", "DevicePoolStats", "DevicePoolReapReport",
    "DeviceLease", "CompletedDeviceEvent", "ManualDeviceEvent", "TorchCudaEvent",
    "BytearrayDeviceBackend", "TorchCudaBackend",
    "DeviceReplicaInfo", "DeviceResidencyStats", "PageDeviceLease",
    "PageResidencyManager",
    "CommitResult", "Transaction",
    "AccessPlan", "TileAccess", "StreamingExecutor",
    "StreamingExecutionReport", "StreamingResult",
    "StreamingReductionResult", "AffineOperation", "AddOperation", "SumReducer",
    "StreamingExecutionError", "StreamingPlanError", "TransactionConflict",
    "OverlappedStreamingExecutor", "PinnedHostStagingPool", "PinnedStagingLease",
    "StorageConfig", "RecoveryReport", "StorageInUse", "StorageFailure",
    "GroupRecord", "GroupStore", "GroupHandle",
    "GroupTransaction", "GroupSnapshot", "GroupCommitResult",
    "GroupConflict", "GroupBoundObjectError", "GroupNotFound",
    "TransferBatch", "TransferEntry",
    "HaloRegion", "DependencyInput", "StencilOperation",
    "stream_gather", "SparseStreamWriter",
    "AppendStreamWriter", "AdapterLoadError", "AdapterContractError",
]

from .core.group import (
    GroupCommitResult,
    GroupHandle,
    GroupSnapshot,
    GroupTransaction,
)
from .core.transaction import CommitResult, Transaction
from .device.pinned_staging import PinnedHostStagingPool, PinnedStagingLease
from .errors import StreamingExecutionError, StreamingPlanError, TransactionConflict
from .execution.overlap import OverlappedStreamingExecutor
from .execution.streaming import (
    AccessPlan,
    AddOperation,
    AffineOperation,
    DependencyInput,
    HaloRegion,
    StencilOperation,
    StreamingExecutionReport,
    StreamingExecutor,
    StreamingReductionResult,
    StreamingResult,
    SumReducer,
    TileAccess,
)
from .execution.streams import AppendStreamWriter, SparseStreamWriter, stream_gather
from .execution.transfer import TransferBatch, TransferEntry
