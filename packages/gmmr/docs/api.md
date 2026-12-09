# API reference

This page is generated from docstrings. Only symbols exported from `gmmr` and
`gmmr.adapters` are public; the stability level of each name is frozen in
[`api_surface_v2.0.txt`](api_surface_v2.0.txt) and defined in
[the specification](spec/v2.0/GMMR_Specification_v2.0.md) §4.1.

Stable names are covered below one by one, because
`tests/test_api_freeze.py` fails the build if a Stable name has no entry
here. Experimental names are grouped: they may change in a minor release, and
the CHANGELOG records every change.

## Runtime

The installed package is an embedded Python runtime, not an HTTP inference server.
`python -m gmmr --device cpu` runs its standalone smoke example; use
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


::: gmmr.Runtime

::: gmmr.MemoryHandle

::: gmmr.Snapshot

::: gmmr.Transaction

::: gmmr.CommitResult

::: gmmr.RuntimeStats

::: gmmr.GCReport

## Descriptors and regions

::: gmmr.MatrixDescriptor

::: gmmr.LayoutDescriptor

::: gmmr.Region

::: gmmr.ResourceBudget

## Metadata and versions

::: gmmr.Manifest

::: gmmr.PageKey

::: gmmr.PageMap

::: gmmr.PageVersion

::: gmmr.SegmentVersion

## Execution

::: gmmr.StreamingExecutor

::: gmmr.OverlappedStreamingExecutor

::: gmmr.StreamingResult

::: gmmr.StreamingReductionResult

::: gmmr.StreamingExecutionReport

::: gmmr.AccessPlan

::: gmmr.TileAccess

## Operators

::: gmmr.AffineOperation

::: gmmr.AddOperation

::: gmmr.SumReducer

::: gmmr.StencilOperation

::: gmmr.HaloRegion

::: gmmr.DependencyInput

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


::: gmmr.StorageConfig

::: gmmr.RecoveryReport

## Group commit

::: gmmr.GroupHandle

::: gmmr.GroupTransaction

::: gmmr.GroupSnapshot

::: gmmr.GroupCommitResult

::: gmmr.GroupRecord

## Data movement and bounded streams

::: gmmr.TransferBatch

::: gmmr.TransferEntry

::: gmmr.stream_gather

::: gmmr.SparseStreamWriter

::: gmmr.AppendStreamWriter

## Leases

::: gmmr.PageLease

## Errors

Every error is a subclass of `GMMRError`. Errors are raised before allocation or
before publication; published data is only ever reported through
`CommitResult.cleanup_errors`.

::: gmmr.ResourceBudgetExceeded

::: gmmr.RuntimeCloseError

::: gmmr.TransactionConflict

::: gmmr.StreamingPlanError

::: gmmr.StreamingExecutionError

::: gmmr.StorageInUse

::: gmmr.StorageFailure

::: gmmr.GroupConflict

::: gmmr.GroupBoundObjectError

::: gmmr.GroupNotFound

::: gmmr.AdapterLoadError

::: gmmr.AdapterContractError

## Adapters

An adapter is discovered through the `gmmr.adapters` entry-point group and must
pass `python -m gmmr.adapters.conformance --adapter <name>`. The core library
never imports an adapter module.

::: gmmr.adapters.MemoryDescriptor

::: gmmr.adapters.NumericalPolicy

::: gmmr.adapters.ResourceProfile

::: gmmr.adapters.OperatorDescriptor

::: gmmr.adapters.DecompositionPolicy

::: gmmr.adapters.MemoryContract

::: gmmr.adapters.MemoryAdapter

::: gmmr.adapters.ReferenceAdapter

::: gmmr.adapters.AdapterInfo

::: gmmr.adapters.ENTRY_POINT_GROUP

::: gmmr.adapters.load

::: gmmr.adapters.registry

::: gmmr.adapters.ConformanceCheck

::: gmmr.adapters.ConformanceReport

::: gmmr.adapters.run_conformance

## Experimental

### Adapter update execution

::: gmmr.adapters.UpdateOperator

::: gmmr.adapters.UpdateExecutionOptions

::: gmmr.planning.update_runtime.UpdateResult

::: gmmr.adapters.build_update_operator

::: gmmr.adapters.UpdateSpec

::: gmmr.adapters.PageTransition

::: gmmr.adapters.BoundSource

::: gmmr.adapters.ReadRegion

::: gmmr.adapters.PageOutputDecomposition

::: gmmr.adapters.PageTilePlan

::: gmmr.adapters.TileScratch


The names below are usable for kernel development and debugging. They may change
in a minor release; changes are announced in `CHANGELOG.md`.

### Device layer

::: gmmr.DevicePool

::: gmmr.DeviceBuffer

::: gmmr.DevicePoolStats

::: gmmr.DevicePoolReapReport

::: gmmr.DeviceLease

::: gmmr.BytearrayDeviceBackend

::: gmmr.TorchCudaBackend

::: gmmr.CompletedDeviceEvent

::: gmmr.ManualDeviceEvent

::: gmmr.TorchCudaEvent

### Residency and lifecycle

::: gmmr.PageResidencyManager

::: gmmr.PageDeviceLease

::: gmmr.DeviceReplicaInfo

::: gmmr.DeviceResidencyStats

::: gmmr.PageLifecycleManager

::: gmmr.PinnedHostStagingPool

::: gmmr.PinnedStagingLease

### Storage internals

::: gmmr.HostStore

::: gmmr.DiskStore

::: gmmr.PageCache

::: gmmr.PageStore

::: gmmr.Replica

::: gmmr.ReplicaCatalog

::: gmmr.content_checksum

::: gmmr.GroupStore
