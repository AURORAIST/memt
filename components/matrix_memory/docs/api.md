# API reference

This page is generated from docstrings. Only symbols exported from `gmmr` and
`memt_stack.matrix_memory.adapters` are public; the stability level of each name is frozen in
[`api_surface_v2.0.txt`](api_surface_v2.0.txt) and defined in
[the specification](spec/v2.0/MatrixMemory_Specification_v2.0.md) §4.1.

Stable names are covered below one by one, because
`tests/test_api_freeze.py` fails the build if a Stable name has no entry
here. Experimental names are grouped: they may change in a minor release, and
the CHANGELOG records every change.

## Runtime

The installed package is an embedded Python runtime, not an HTTP inference server.
`python -m memt_stack.matrix_memory --device cpu` runs its standalone smoke example; use
`Runtime.open(device=..., budget=..., storage=...)` to embed it in a model.

The existing Stable export list is unchanged. `Runtime.execute_update` and the
experimental update SPI are the supported research integration entry points,
not a promise of minor-release compatibility. Source zero is the frozen
transaction base; extra sources are explicitly ordered. Use
`UpdateExecutionOptions` to select FIFO, VABP or VE-VABP and depth one or two.
A kernel writes the entire candidate output, respects the declared dependency
and workspace contracts, and returns None. It must not mutate input views,
retain borrowed views, or submit work on an unrelated stream.

PlanningLease, ready queues, candidate registries and journal encoders are
private implementation details. Entry budgets cover accounted runtime metadata,
not arbitrary Python heap allocation inside adapter callbacks. A successful
CPU conformance run does not certify CUDA overlap or physical crash durability.


::: memt_stack.matrix_memory.Runtime

::: memt_stack.matrix_memory.MemoryHandle

::: memt_stack.matrix_memory.Snapshot

::: memt_stack.matrix_memory.Transaction

::: memt_stack.matrix_memory.CommitResult

::: memt_stack.matrix_memory.RuntimeStats

::: memt_stack.matrix_memory.GCReport

## Descriptors and regions

::: memt_stack.matrix_memory.MatrixDescriptor

::: memt_stack.matrix_memory.LayoutDescriptor

::: memt_stack.matrix_memory.Region

::: memt_stack.matrix_memory.ResourceBudget

## Metadata and versions

::: memt_stack.matrix_memory.Manifest

::: memt_stack.matrix_memory.PageKey

::: memt_stack.matrix_memory.PageMap

::: memt_stack.matrix_memory.PageVersion

::: memt_stack.matrix_memory.SegmentVersion

## Execution

::: memt_stack.matrix_memory.StreamingExecutor

::: memt_stack.matrix_memory.OverlappedStreamingExecutor

::: memt_stack.matrix_memory.StreamingResult

::: memt_stack.matrix_memory.StreamingReductionResult

::: memt_stack.matrix_memory.StreamingExecutionReport

::: memt_stack.matrix_memory.AccessPlan

::: memt_stack.matrix_memory.TileAccess

## Operators

::: memt_stack.matrix_memory.AffineOperation

::: memt_stack.matrix_memory.AddOperation

::: memt_stack.matrix_memory.SumReducer

::: memt_stack.matrix_memory.StencilOperation

::: memt_stack.matrix_memory.HaloRegion

::: memt_stack.matrix_memory.DependencyInput

`OverlappedStreamingExecutor.reduce()` stays on the sequential path: a
reduction returns a host scalar, so overlapping it would change the accumulation
order. See the specification §6.7.

## Durability

Storage schema 2 writes an explicit checksummed schema in each transaction body
and in checkpoints. The reader accepts schema 1 checkpoints, legacy individual
records and historical unversioned transaction frames. Unknown schemas are
rejected before journal repair or orphan removal. A successful checkpoint
rewrites the directory's checkpoint in the current schema. Older builds are
not supported for opening or downgrading schema 2 directories; back up a closed
store before upgrading. This is a logical format contract, not a claim of
physical power-loss validation. On Windows, fsync-enabled checkpoint reset
remains disabled.


::: memt_stack.matrix_memory.StorageConfig

::: memt_stack.matrix_memory.RecoveryReport

## Group commit

::: memt_stack.matrix_memory.GroupHandle

::: memt_stack.matrix_memory.GroupTransaction

::: memt_stack.matrix_memory.GroupSnapshot

::: memt_stack.matrix_memory.GroupCommitResult

::: memt_stack.matrix_memory.GroupRecord

## Data movement and bounded streams

::: memt_stack.matrix_memory.TransferBatch

::: memt_stack.matrix_memory.TransferEntry

::: memt_stack.matrix_memory.stream_gather

::: memt_stack.matrix_memory.SparseStreamWriter

::: memt_stack.matrix_memory.AppendStreamWriter

## Leases

::: memt_stack.matrix_memory.PageLease

## Errors

Every error is a subclass of `GMMRError`. Errors are raised before allocation or
before publication; published data is only ever reported through
`CommitResult.cleanup_errors`.

::: memt_stack.matrix_memory.ResourceBudgetExceeded

::: memt_stack.matrix_memory.RuntimeCloseError

::: memt_stack.matrix_memory.TransactionConflict

::: memt_stack.matrix_memory.StreamingPlanError

::: memt_stack.matrix_memory.StreamingExecutionError

::: memt_stack.matrix_memory.StorageInUse

::: memt_stack.matrix_memory.StorageFailure

::: memt_stack.matrix_memory.GroupConflict

::: memt_stack.matrix_memory.GroupBoundObjectError

::: memt_stack.matrix_memory.GroupNotFound

::: memt_stack.matrix_memory.AdapterLoadError

::: memt_stack.matrix_memory.AdapterContractError

## Adapters

An adapter is discovered through the `memt_stack.matrix_memory.adapters` entry-point group and must
pass `python -m memt_stack.matrix_memory.adapters.conformance --adapter <name>`. The core library
never imports an adapter module.

::: memt_stack.matrix_memory.adapters.MemoryDescriptor

::: memt_stack.matrix_memory.adapters.NumericalPolicy

::: memt_stack.matrix_memory.adapters.ResourceProfile

::: memt_stack.matrix_memory.adapters.OperatorDescriptor

::: memt_stack.matrix_memory.adapters.DecompositionPolicy

::: memt_stack.matrix_memory.adapters.MemoryContract

::: memt_stack.matrix_memory.adapters.MemoryAdapter

::: memt_stack.matrix_memory.adapters.ReferenceAdapter

::: memt_stack.matrix_memory.adapters.AdapterInfo

::: memt_stack.matrix_memory.adapters.ENTRY_POINT_GROUP

::: memt_stack.matrix_memory.adapters.load

::: memt_stack.matrix_memory.adapters.registry

::: memt_stack.matrix_memory.adapters.ConformanceCheck

::: memt_stack.matrix_memory.adapters.ConformanceReport

::: memt_stack.matrix_memory.adapters.run_conformance

## Experimental

### Adapter update execution

::: memt_stack.matrix_memory.adapters.UpdateOperator

::: memt_stack.matrix_memory.adapters.UpdateExecutionOptions

::: memt_stack.matrix_memory.planning.update.update_runtime.UpdateResult

::: memt_stack.matrix_memory.adapters.build_update_operator

::: memt_stack.matrix_memory.adapters.UpdateSpec

::: memt_stack.matrix_memory.adapters.PageTransition

::: memt_stack.matrix_memory.adapters.BoundSource

::: memt_stack.matrix_memory.adapters.ReadRegion

::: memt_stack.matrix_memory.adapters.PageOutputDecomposition

::: memt_stack.matrix_memory.adapters.PageTilePlan

::: memt_stack.matrix_memory.adapters.TileScratch


The names below are usable for kernel development and debugging. They may change
in a minor release; changes are announced in `CHANGELOG.md`.

### Device layer

::: memt_stack.matrix_memory.DevicePool

::: memt_stack.matrix_memory.DeviceBuffer

::: memt_stack.matrix_memory.DevicePoolStats

::: memt_stack.matrix_memory.DevicePoolReapReport

::: memt_stack.matrix_memory.DeviceLease

::: memt_stack.matrix_memory.BytearrayDeviceBackend

::: memt_stack.matrix_memory.TorchCudaBackend

::: memt_stack.matrix_memory.CompletedDeviceEvent

::: memt_stack.matrix_memory.ManualDeviceEvent

::: memt_stack.matrix_memory.TorchCudaEvent

### Residency and lifecycle

::: memt_stack.matrix_memory.PageResidencyManager

::: memt_stack.matrix_memory.PageDeviceLease

::: memt_stack.matrix_memory.DeviceReplicaInfo

::: memt_stack.matrix_memory.DeviceResidencyStats

::: memt_stack.matrix_memory.PageLifecycleManager

::: memt_stack.matrix_memory.PinnedHostStagingPool

::: memt_stack.matrix_memory.PinnedStagingLease

### Storage internals

::: memt_stack.matrix_memory.HostStore

::: memt_stack.matrix_memory.DiskStore

::: memt_stack.matrix_memory.PageCache

::: memt_stack.matrix_memory.PageStore

::: memt_stack.matrix_memory.Replica

::: memt_stack.matrix_memory.ReplicaCatalog

::: memt_stack.matrix_memory.content_checksum

::: memt_stack.matrix_memory.GroupStore
