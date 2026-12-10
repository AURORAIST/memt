# VABP Step 2 — Snapshot-Bound PageVersion Footprints

**Status:** Implemented on `research/vabp-runtime-integration`  
**Scope:** Planning metadata only; no Runtime execution integration yet.

## 1. What changed

Added `memt_stack.matrix_memory.planning.batch.footprint` with four pieces:

- `BatchBindings`: captures one admission Snapshot per distinct source MemoryObject for tasks using `read_mode="batch_snapshot"`, under the Runtime metadata lock.
- `ObjectReadFootprint`: retains the Snapshot, descriptor, and the existing immutable `PageMap.entries` tuple. It does not build a second list of all Pages.
- `PageVersionFootprint`: lazily resolves each PageMap entry to the immutable PageVersion identity, content generation, valid shape, dtype, and byte length.
- `VersionAwareCostModel`: estimates incremental DevicePool upload bytes using `(runtime_id, page_version_id)`, current PageResidencyManager observations, and a conservative bounded model of pages selected earlier in the proposed order.

## 2. Correctness properties

1. Two tasks reading the same object through the same batch admission Snapshot resolve to the same PageVersion IDs.
2. A later committed update produces new PageVersion IDs; an earlier BatchBindings object continues to resolve its pinned old versions.
3. Duplicate references to the same object inside one task do not double-count its Pages.
4. A deferred `after_dependencies` read is explicitly marked as unbound. The cost model rejects it until its post-commit Snapshot is captured; it never substitutes the admission Snapshot.
5. Planning is observational only: it does not allocate DevicePool buffers, acquire Device/Page leases, mutate the residency LRU, or evict replicas.
6. The planner commits its cost-model state only after selecting a task. Repeated reads of an already-resident or previously admitted PageVersion are not charged twice while the conservative model has room.

## 3. Cost-model boundary

The estimate is intentionally conservative, not a promise of actual transfer bytes:
- Existing resident bytes are taken from `PageResidencyManager.stats()`.
- Existing replicas are queried by exact PageVersion ID.
- A newly selected Page is assumed reusable only if its bytes fit in the remaining capacity.
- The first implementation does not predict eviction of existing replicas. If the pool is full, it may overestimate repeated reads rather than invent a cache hit.
- Output buffers, workspaces, alignment, and in-flight leases remain governed by GMMR's existing `AccessPlan`; they are not reimplemented here.

The metric is called estimated transfer bytes because CPU's BytearrayDeviceBackend is also supported. On CUDA this corresponds to estimated Host-to-Device input bytes, subject to later runtime execution and eviction.

## 4. Focused regression coverage added

`tests/planning/test_footprint.py` covers:
- one shared Snapshot for repeated reads of the same object;
- PageVersion identity changes after a committed overwrite while old versions remain pinned;
- same-version reuse accounting across two independent tasks;
- explicit deferred state for post-dependency reads;
- rejection of handles from another Runtime.

These tests were executed by the repository CI on the draft pull request. The full matrix passed on Ubuntu and Windows with Python 3.10–3.13. The Ubuntu Python 3.12 run reported 339 tests, all passing, with 2 environment-dependent skips.

## 5. Deliberate non-goals for this step

- No call to `Runtime.map()` or `Runtime.reduce()` is made by VABP yet.
- No post-dependency Snapshot is captured yet.
- No task is executed and no transaction is committed by the planner.
- No tile-level schedule or global optimum is claimed.
- No Stable public API surface is changed.

## 6. Next implementation step

Implement the serial batch executor and a private StreamingExecutor entry point that accepts caller-owned input Snapshots without closing them. For `after_dependencies` tasks, capture a fresh Snapshot only after predecessor transactions commit. Keep GMMR's existing execution, lease, transaction, and cleanup paths authoritative.
