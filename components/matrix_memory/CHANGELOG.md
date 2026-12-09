# GMMR Change Log

## v2.0.1 — durability, GC and group-commit correctness

No public names changed; the frozen v2.0 surface is untouched.

- **Durable commit protocol.** A commit now re-checks its transaction baseline
  under the commit lock before anything reaches the journal, journals the Root
  record before publishing the in-memory root, and fails closed (instead of
  deleting candidate Pages) if a journaled root cannot be published. A losing
  concurrent transaction no longer leaves a Root record that recovery would
  replay as committed.
- **Recovery.** A damaged journal tail is truncated to the last valid byte
  offset, flushed and fsynced per configuration; truncation failure refuses
  further writes instead of appending behind the damaged bytes. `state.json` is
  classified as absent / valid / corrupted / unsupported-version instead of
  collapsing every failure to "absent", so a damaged checkpoint can no longer
  reopen as an empty Runtime. A journal whose first replayed record does not
  continue the checkpoint sequence refuses to open.
- **GC and compaction.** PageVersion deletion is preceded by a journaled `drop`
  record; pack compaction journals the new Page locations after the replacement
  pack is durable and before the source pack is removed; sealed packs are now
  fsynced (previously only open writers were covered by the data fsync).
- **Root operations.** `delete_matrix()`, `begin_group()` and
  `GroupHandle.delete()` journal before mutating memory, so a failed append can
  no longer disagree with the post-restart state.
- **Groups.** `GroupSnapshot.snapshot_for()` exposes the frozen member Snapshot
  for reading; staged transactions are detached before post-publish work, so a
  checkpoint failure can no longer let `rollback()` delete published data;
  `GroupRecord.members` is a read-only mapping.
- **Device allocation.** `DevicePool` uses best-fit instead of first-fit, so a
  small request no longer consumes the largest free range and starves a later
  larger allocation.
- **Execution.** Repeated dependency-free maps alternate their scan direction,
  so each pass starts on the Pages the previous pass left resident (8 → 2
  uploads in the 8-Page / 6-cache-Page case). Halo, previous-output and
  reduction order are unchanged.
- **Adapter conformance.** `failure_rollback` additionally checks PageVersion,
  Manifest and pending-PageVersion leaks; `no_hidden_allocations` also bounds
  peak device bytes instead of only the steady state.
- 32 new tests (335 total, 1 platform-skipped).

## v2.0.0 — API freeze

- Added `docs/api_surface_v2.0.txt`: the frozen public surface (79 `gmmr`
  names + 15 `memt_stack.matrix_memory.adapters` names), enforced by
  `tests/test_api_freeze.py` (bidirectional diff against `__all__`,
  level validation, clarification that every Stable name has an API reference).
- Re-graded every public name: 54 `gmmr` names + the 15 adapter names are
  Stable, 25 are Experimental.
- **Breaking:** `PageInfo`, `PageFragment`, `PageResolver` and `ObjectRecord`
  are no longer exported from the package root. Import them from
  `memt_stack.matrix_memory.core.page_resolver` / `memt_stack.matrix_memory.storage.metadata_store`.
- **Breaking (semantics made explicit):** reductions always run sequentially.
  `OverlappedStreamingExecutor.reduce()` is now a stated contract instead of an
  undocumented fallback (Q9; `test_reduce_stays_sequential`).
- `memt_stack.matrix_memory.adapters` promoted from Experimental to Stable.
- Specification merged to v2.0: durability, group commit, data movement,
  bounded streams and the adapter SPI now have normative text. Historical
  per-milestone design notes are kept in git history only; the repository ships
  the current contract.
- Added `docs/guides/migrating-to-2.0.md` with before/after code for every
  breaking change.
- Acceptance matrix gains `➖` (decided out) and `⏳` (`cuda-pending`) states:
  C-56 → `➖`, C-42/C-50 → `⏳`, C-71/C-74 → ✅.
- 11 new tests (303 total).

## v1.5.0 — Bounded data streams and the adapter SPI

- Added `stream_gather`: index gather along one axis with bounded Host reads and
  one atomic publication.
- Added `SparseStreamWriter` (chunked COO updates) and `AppendStreamWriter`
  (chunked axis append), both publishing once and rolling back on failure.
- Added `memt_stack.matrix_memory.adapters` (Experimental): `MemoryDescriptor`, `NumericalPolicy`,
  `ResourceProfile`, `OperatorDescriptor`, `DecompositionPolicy`,
  `MemoryContract`, `MemoryAdapter`.
- Added entry-point resolution (`memt_stack.matrix_memory.adapters` group) with explicit
  `AdapterLoadError`, a NumPy `ReferenceAdapter`, and the
  `python -m memt_stack.matrix_memory.adapters.conformance` suite (10 checks).
- Added `tests/adapters/examples/memt_reference.py` as the minimal MemT-shaped
  adapter example; the core still imports no adapter.
- 24 new tests (292 total).
- CI gains a coverage gate (`fail_under = 85`, current 86%) and a `docs` job
  that runs `mkdocs build --strict` (C-71, C-74).
- Cross-directory links in `docs/index.md` and `docs/runtime-design.md` now use
  absolute repository URLs so the strict docs build has no warnings.

## v1.4.0 — Durability, group commit and data movement

- Added `StorageConfig`, `Runtime.open(..., storage=...)`, an append-only CRC
  journal, checkpoint compaction and crash recovery (`RecoveryReport`).
  Recovery replays only committed records, discards a torn journal tail, deletes
  orphan data files and fails closed with `DataCorruption` when referenced data
  is missing. A single-writer directory lock reports `StorageInUse`.
- Added multi-object atomic publication: `Runtime.begin_group`, `GroupHandle`,
  `GroupTransaction`, `GroupSnapshot` and `GroupRecord`/`GroupStore`. Members
  freeze their object root, reads resolve through the group root, and one CAS
  publishes every member or none.
- Added `TransferBatch` with adjacent-range coalescing and a hard batch budget.
- Added `Transaction.relayout(descriptor)` to re-page a matrix while preserving
  shape, dtype, values and old Snapshots.
- Added pack compaction during `Runtime.collect_garbage()` with a
  double-space check that reports `compaction_skipped`.
- Added dependency operators: `HaloRegion`, `DependencyInput`, the
  `dependencies`/`dependency_mode` contract and `StencilOperation`.
- `RuntimeStats` gained `storage_mode`, `journal_bytes`,
  `recovery_discarded_records` and compaction counters.
- 40 new tests (268 total).

## v1.2.0 — Public release hardening

- Fixed `PageCache` spinning forever when every resident Page was pinned; the
  cache now serves only replicas it admitted. `HostStore.create_host_replica`
  remains available as a raw primitive.
- Enforced the storage budget on the non-packed Page path.
- Counted metadata identities once in the budget; PageMap entries are
  references and are no longer double counted.
- Reported real staging disk usage, including intermediate extents left by
  repeated rewrites of the same candidate Page.
- Recorded cleanup failures from overlapped execution in `cleanup_errors`
  instead of swallowing them.
- `Runtime.close()` reports every blocker in one `RuntimeCloseError` and stays
  usable for a retry; `__exit__` no longer masks the original exception.
- A failed `Transaction` constructor no longer leaks its base Snapshot.
- Single-sourced `memt_stack.matrix_memory.__version__`, Apache-2.0 package metadata, CUDA and dev
  extras, a console entry point, `py.typed`, and a CI workflow.
- Added a bounded checksum verification cache (Host, Disk and region paths),
  `Runtime.metrics()`, and `python -m benchmarks` for reproducible results.

## v1.1.0 — Standalone matrix runtime

- Added a default Runtime entry point, installer smoke command and resource budget.
- Publish sealed candidate extents directly and keep new output objects private until publish.
- Execute independent logical Regions, including grouped Pages and oversized logical Pages.
- Added transactional resize with preserved overlap and explicit fill values.
- Verified A/B/C workflows, a matched CUDA storage comparison, and a 4 GiB CUDA matrix.

## v1.0.0 — Step 4 Overlapped GPU Streaming

- Added fixed-capacity `PinnedHostStagingPool` with leased slots and separate
  H2D/D2H staging budgets.
- Added lease-checked asynchronous H2D and D2H copy methods to DevicePool and
  DeviceLease.
- Added CUDA backend non-blocking pinned-memory transfers on explicit Streams.
- Added `PageResidencyManager.lease_page_async()` and retained upload staging
  until the H2D Event completes.
- Added synchronous-reader protection when a Page replica is still uploading.
- Extended AccessPlan with fixed pipeline-depth accounting and two-slot
  PageResidency/DevicePool preflight.
- Added `OverlappedStreamingExecutor` with independent H2D, compute and D2H
  Streams, bounded two-slot scheduling and Event-based dependencies.
- Kept output writeback in disk-backed transaction staging and retained one
  atomic Manifest publication.
- Added explicit overlap and pinned-staging metrics to StreamingExecutionReport.
- Added CPU reference example, real-CUDA sequential-vs-overlap benchmark and
  tests for staging ownership, async copy APIs, COW, rollback and pool bounds.
- Carried v0.9.1 numeric, Snapshot, reducer partial and commit fixes into v1.0.
- Queue the next H2D before the dependent D2H, and retain transferred Host
  buffers through Event recording and synchronization failures.
- Verified overlap on the RTX 4060 Laptop GPU with a longer-kernel diagnostic.
  Reduction remains on the sequential path. See VALIDATION.md for the affine
  benchmark.

## v0.9.0 — Step 3 Sequential GPU Streaming

- Added lazy, byte-accounted AccessPlan and page-wise map/reduce execution.
- Added single-Stream execution, output/workspace buffers, rollback and atomic
  Manifest publication for matrices larger than the DevicePool.
- Added CPU reference and optional CUDA examples.

## v0.8.0 — Runtime-integrated PageVersion Device Residency

- Added PageResidencyManager, DeviceReplicaInfo, PageDeviceLease, bounded device
  LRU, upload/readback, checksum verification and GC retirement.

## v0.7.0 — DeviceLease / CUDA Event Lifetime

- Added DeviceLease, multi-Stream Event tracking, deferred release and DevicePool.reap().

## v0.6.0 — DevicePool

- Added fixed-capacity DevicePool, aligned suballocation, generations, metrics
  and deterministic BytearrayDeviceBackend.

## v0.5.0 — Page Lifecycle

- Added PageLease, pending publication protection, Snapshot-aware GC, deferred
  reclamation and LRU pin protection.

## v0.4.0 — Bounded Host Working Set

- Added immutable DiskStore backing, byte-bounded Host PageCache and disk-backed
  transaction staging.
