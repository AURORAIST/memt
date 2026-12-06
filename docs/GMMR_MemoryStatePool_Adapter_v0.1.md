# GMMR-backed MemT MemoryStatePool — Integration Design v0.1

**Target MemT revision:** `main` at `d59a276c130cbe14557b39401d24d91601880eb9`  
**Development branch:** `research/gmmr-memory-state-pool`  
**GMMR target:** `AURORAIST/gmmr` 2.0.1 Stable API  
**Adapter package:** `gmmr_memt` (independently installable; no MemT-specific code in GMMR core)

---

## 1. Decision

Implement GMMR as an alternative backend for MemT's existing `MemoryStatePool` / `MemoryStep` contract.

Do **not**:
- add MemT-specific classes to GMMR core;
- force MemT's multi-stage execution into GMMR's map/reduce `MemoryAdapter` SPI;
- run GMMR DevicePool beside a second, independently managed MemT page cache;
- change MemT's numerical kernels or state-update equations.

The MemT `ExecutionAdapter` remains responsible for algorithm-specific stages and kernels. `gmmr_memt` supplies the versioned storage, snapshot, transaction, page-lease, and completion-lifetime backend.

## 2. Why this is the right boundary

The current MemT runtime already defines:
- `MemoryStatePool`: object lifecycle, versioning, copy, bundle and step admission;
- `MemoryStep`: readers, candidate writers, bindings, tiled execution, commit and close;
- `ExecutionAdapter`: MemT-specific plan/execute behavior;
- `MatrixContract`: matrix IDs, shapes, tile shapes, dtypes and supported modes.

The current `MatrixPoolBridge` is a reference implementation of this contract, but `PagedStatePool` still reaches into concrete `PagePool` internals for page validation, transfer pins, slot pins, page views and address-table construction. That prevents a backend with its own physical allocator from being plugged in cleanly.

The first prerequisite is therefore to make the page-lease boundary backend-neutral. The GMMR adapter should not impersonate a MemT `PageLease` by exposing private fields such as `physical.slot_id`.

## 3. Object mapping

One MemT logical `object_id` maps to one GMMR `GroupHandle`.

Each MemT `MatrixDescriptor.matrix_id` maps to one GMMR `MemoryHandle` inside that group:

```text
MemT object_id
└── GMMR GroupHandle
    ├── matrix_id: layer0.head0 -> MemoryHandle
    ├── matrix_id: layer0.head1 -> MemoryHandle
    ├── matrix_id: layer1.head0 -> MemoryHandle
    └── ...
```

Each matrix initially uses one complete logical Page whose shape equals its MemT matrix shape. This keeps the first adapter compatible with the existing full-working-set MemT execution path. Sub-Page tiling is a later extension.

Why a group instead of one flattened matrix:
- MemT already addresses state by `matrix_id` and 2-D `Region`;
- each matrix keeps its own descriptor and PageVersion lineage;
- GMMR `GroupSnapshot` pins a consistent set of matrix versions;
- GMMR `GroupTransaction` publishes all changed matrices under one group-root switch.

## 4. Read and write lifecycle

### Query / read-only step

1. `MemoryStep.add_reader(object_id)` opens a GMMR `GroupSnapshot`.
2. Each requested matrix resolves its member `Snapshot`.
3. The adapter acquires `PageDeviceLease` objects for the required immutable PageVersions.
4. `read_page_table` exposes the leased page addresses to the existing MemT kernel.
5. The completion Event is registered with the leases.
6. `close` releases leases and the GroupSnapshot only after registered device work is complete.

### Commit / candidate step

1. `MemoryStep.add_writer(source, target, plan)` opens a GMMR `GroupTransaction` for the target group.
2. The source GroupSnapshot remains fixed for the whole step.
3. `write_page_table` allocates one bounded GMMR DevicePool scratch buffer per output matrix Page. These are mutable execution buffers, not published PageVersions.
4. The existing MemT kernel writes into those scratch buffers.
5. `commit(completion, fenced)` waits for or validates completion, copies each output buffer into its corresponding GMMR Transaction, then commits the GroupTransaction.
6. The group root changes once, so readers see either the previous complete matrix set or the new complete matrix set.
7. Any failure before group publication rolls back the GroupTransaction and releases scratch buffers.

The first implementation may use synchronous D2H staging at commit. It must preserve correctness and bounded memory before adding asynchronous pinned-staging overlap.

## 5. One physical allocator

The GMMR adapter owns one GMMR Runtime and one GMMR DevicePool for the MemT state backend.

The existing MemT `PagedStatePool` must become a slot/lifecycle facade in GMMR mode; it must not allocate a second set of physical PagePools. GMMR's PageResidencyManager owns PageVersion residency and LRU eviction. The adapter must not maintain another page LRU.

MemT's session/slot registry can remain as metadata and request admission. It must not independently pin, evict, or account for the same physical state pages.

## 6. Required backend-neutral lease contract

Introduce a small internal protocol for the objects returned by `MemoryStatePool.bundle(object_id)`:

- `view()`: read-only tensor/array view of the leased Page;
- `address`: device pointer for page-table construction;
- `use_on(stream)` / `track_event(event)`: associate asynchronous use with the lease;
- `close(wait=False)`: release only after all recorded uses complete;
- `byte_length`, `dtype`, `shape`, `page_version_id`: immutable metadata.

The PagedStatePool delegate path should call backend methods for validation, pinning, transfer lifetime, page views and address tables. It must not inspect concrete PagePool internals.

For the existing MatrixPoolBridge, provide a thin wrapper around its current PageLease. For GMMR, wrap `PageDeviceLease`.

## 7. Minimal implementation sequence

### Step 1 — Decouple PagedStatePool from PagePool internals
- Add the generic page-lease protocol.
- Move pin/transfer/page-table operations behind the MemoryStatePool delegate.
- Preserve MatrixPoolBridge behavior as the reference backend.
- Add an option for a delegate-owned physical allocator so GMMR mode does not allocate MemT PagePools.

### Step 2 — Implement the GMMR group backend
- Add `gmmr_memt.GMMRMemoryStatePool`.
- Implement create/drop/copy/write/bundle/step.
- Map one MemT object to one GMMR GroupHandle and one matrix to one GMMR MemoryHandle.
- Implement GroupSnapshot and GroupTransaction lifecycle.
- Implement bounded scratch output buffers from the GMMR DevicePool.

### Step 3 — Integrate with the existing MemT ExecutionAdapter
- Keep MemT's existing `ExecutionAdapter.plan/execute/execute_stage` and numerical kernels unchanged.
- Route read/write page tables through GMMR leases and scratch buffers.
- Disable the legacy MemT page LRU when GMMR owns residency.
- Start with FULL_WORKING_SET mode; reject TILED mode explicitly until its streaming contract is implemented.

### Step 4 — Correctness and bounded-resource acceptance
- Query reads one fixed GroupSnapshot across all matrices.
- Commit publishes all changed matrices atomically through one GroupTransaction.
- A failed stage never publishes a partial matrix set.
- Device leases remain alive through completion Events.
- DevicePool and scratch use remain within the configured fixed budget.
- MatrixPoolBridge continues to pass its existing contract tests.

## 8. Explicit non-goals for the first adapter

- No changes to MemT's `compute.packed` or model kernels.
- No new MemT-specific allocator or LRU.
- No GMMR Stable API changes.
- No cross-process shared Runtime.
- No automatic sub-Page tiling.
- No claim of performance improvement until the same workload is run against both backends.

## 9. Immediate next implementation

Start with Step 1 only: refactor the PagedStatePool delegate boundary so the reference MatrixPoolBridge remains behaviorally unchanged while physical page ownership becomes replaceable. Do not implement the GMMR backend until this boundary no longer exposes `PagePool`-specific fields.
