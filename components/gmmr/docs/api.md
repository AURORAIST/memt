# API reference

This page is generated from docstrings. Only symbols exported from `gmmr` and
`memt_stack.gmmr.adapters` are public; the stability level of each name is frozen in
[`api_surface_v2.0.txt`](api_surface_v2.0.txt) and defined in
[the specification](spec/v2.0/GMMR_Specification_v2.0.md) §4.1.

Stable names are covered below one by one, because
`tests/test_api_freeze.py` fails the build if a Stable name has no entry
here. Experimental names are grouped: they may change in a minor release, and
the CHANGELOG records every change.

## Runtime

The installed package is an embedded Python runtime, not an HTTP inference server.
`python -m memt_stack.gmmr --device cpu` runs its standalone smoke example; use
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


::: memt_stack.gmmr.Runtime

::: memt_stack.gmmr.MemoryHandle

::: memt_stack.gmmr.Snapshot

::: memt_stack.gmmr.Transaction

::: memt_stack.gmmr.CommitResult

::: memt_stack.gmmr.RuntimeStats

::: memt_stack.gmmr.GCReport

## Descriptors and regions

::: memt_stack.gmmr.MatrixDescriptor

::: memt_stack.gmmr.LayoutDescriptor

::: memt_stack.gmmr.Region

::: memt_stack.gmmr.ResourceBudget

## Metadata and versions

::: memt_stack.gmmr.Manifest

::: memt_stack.gmmr.PageKey

::: memt_stack.gmmr.PageMap

::: memt_stack.gmmr.PageVersion

::: memt_stack.gmmr.SegmentVersion

## Execution

::: memt_stack.gmmr.StreamingExecutor

::: memt_stack.gmmr.OverlappedStreamingExecutor

::: memt_stack.gmmr.StreamingResult

::: memt_stack.gmmr.StreamingReductionResult

::: memt_stack.gmmr.StreamingExecutionReport

::: memt_stack.gmmr.AccessPlan

::: memt_stack.gmmr.TileAccess

## Operators

::: memt_stack.gmmr.AffineOperation

::: memt_stack.gmmr.AddOperation

::: memt_stack.gmmr.SumReducer

::: memt_stack.gmmr.StencilOperation

::: memt_stack.gmmr.HaloRegion

::: memt_stack.gmmr.DependencyInput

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


::: memt_stack.gmmr.StorageConfig

::: memt_stack.gmmr.RecoveryReport

## Group commit

::: memt_stack.gmmr.GroupHandle

::: memt_stack.gmmr.GroupTransaction

::: memt_stack.gmmr.GroupSnapshot

::: memt_stack.gmmr.GroupCommitResult

::: memt_stack.gmmr.GroupRecord

## Data movement and bounded streams

::: memt_stack.gmmr.TransferBatch

::: memt_stack.gmmr.TransferEntry

::: memt_stack.gmmr.stream_gather

::: memt_stack.gmmr.SparseStreamWriter

::: memt_stack.gmmr.AppendStreamWriter

## Leases

::: memt_stack.gmmr.PageLease

## Errors

Every error is a subclass of `GMMRError`. Errors are raised before allocation or
before publication; published data is only ever reported through
`CommitResult.cleanup_errors`.

::: memt_stack.gmmr.ResourceBudgetExceeded

::: memt_stack.gmmr.RuntimeCloseError

::: memt_stack.gmmr.TransactionConflict

::: memt_stack.gmmr.StreamingPlanError

::: memt_stack.gmmr.StreamingExecutionError

::: memt_stack.gmmr.StorageInUse

::: memt_stack.gmmr.StorageFailure

::: memt_stack.gmmr.GroupConflict

::: memt_stack.gmmr.GroupBoundObjectError

::: memt_stack.gmmr.GroupNotFound

::: memt_stack.gmmr.AdapterLoadError

::: memt_stack.gmmr.AdapterContractError

## Adapters

An adapter is discovered through the `memt_stack.gmmr.adapters` entry-point group and must
pass `python -m memt_stack.gmmr.adapters.conformance --adapter <name>`. The core library
never imports an adapter module.

::: memt_stack.gmmr.adapters.MemoryDescriptor

::: memt_stack.gmmr.adapters.NumericalPolicy

::: memt_stack.gmmr.adapters.ResourceProfile

::: memt_stack.gmmr.adapters.OperatorDescriptor

::: memt_stack.gmmr.adapters.DecompositionPolicy

::: memt_stack.gmmr.adapters.MemoryContract

::: memt_stack.gmmr.adapters.MemoryAdapter

::: memt_stack.gmmr.adapters.ReferenceAdapter

::: memt_stack.gmmr.adapters.AdapterInfo

::: memt_stack.gmmr.adapters.ENTRY_POINT_GROUP

::: memt_stack.gmmr.adapters.load

::: memt_stack.gmmr.adapters.registry

::: memt_stack.gmmr.adapters.ConformanceCheck

::: memt_stack.gmmr.adapters.ConformanceReport

::: memt_stack.gmmr.adapters.run_conformance

## Experimental

### Adapter update execution

::: memt_stack.gmmr.adapters.UpdateOperator

::: memt_stack.gmmr.adapters.UpdateExecutionOptions

::: memt_stack.gmmr.planning.update_runtime.UpdateResult

::: memt_stack.gmmr.adapters.build_update_operator

::: memt_stack.gmmr.adapters.UpdateSpec

::: memt_stack.gmmr.adapters.PageTransition

::: memt_stack.gmmr.adapters.BoundSource

::: memt_stack.gmmr.adapters.ReadRegion

::: memt_stack.gmmr.adapters.PageOutputDecomposition

::: memt_stack.gmmr.adapters.PageTilePlan

::: memt_stack.gmmr.adapters.TileScratch


The names below are usable for kernel development and debugging. They may change
in a minor release; changes are announced in `CHANGELOG.md`.

### Device layer

::: memt_stack.gmmr.DevicePool

::: memt_stack.gmmr.DeviceBuffer

::: memt_stack.gmmr.DevicePoolStats

::: memt_stack.gmmr.DevicePoolReapReport

::: memt_stack.gmmr.DeviceLease

::: memt_stack.gmmr.BytearrayDeviceBackend

::: memt_stack.gmmr.TorchCudaBackend

::: memt_stack.gmmr.CompletedDeviceEvent

::: memt_stack.gmmr.ManualDeviceEvent

::: memt_stack.gmmr.TorchCudaEvent

### Residency and lifecycle

::: memt_stack.gmmr.PageResidencyManager

::: memt_stack.gmmr.PageDeviceLease

::: memt_stack.gmmr.DeviceReplicaInfo

::: memt_stack.gmmr.DeviceResidencyStats

::: memt_stack.gmmr.PageLifecycleManager

::: memt_stack.gmmr.PinnedHostStagingPool

::: memt_stack.gmmr.PinnedStagingLease

### Storage internals

::: memt_stack.gmmr.HostStore

::: memt_stack.gmmr.DiskStore

::: memt_stack.gmmr.PageCache

::: memt_stack.gmmr.PageStore

::: memt_stack.gmmr.Replica

::: memt_stack.gmmr.ReplicaCatalog

::: memt_stack.gmmr.content_checksum

::: memt_stack.gmmr.GroupStore
