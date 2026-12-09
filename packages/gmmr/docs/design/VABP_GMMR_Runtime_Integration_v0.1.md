# VABP × GMMR Runtime Integration — Design v0.1

**Status:** Integration design, not an implementation claim  
**Target repository:** `AURORAIST/gmmr`  
**Base:** `main` at GMMR 2.0.1, commit `b06f0735c9077a6a792b534f2265d953c1bf9138`  
**Branch:** `research/vabp-runtime-integration`  
**Working name:** Version-Aware Batch Planner (VABP)

---

## 1. Decision

VABP is not another cache manager, storage manager, or GPU executor. It is a **batch-level planning layer** that chooses a legal execution order for a set of already-declared operations, using version identity, dependencies, and the expected page working set.

GMMR remains authoritative for:
- logical object, Manifest, SegmentVersion, PageVersion and Snapshot identity;
- COW transactions and atomic publication;
- Page leases, device leases, Event lifetimes and reclamation;
- bounded DevicePool and PageResidencyManager;
- actual tile execution, transfers, staging and error handling.

VABP owns only:
- a batch task description;
- an explicit dependency DAG;
- a version-aware read/write footprint;
- candidate legal order generation;
- a scheduling decision and an explanation of its estimated cost.

**No duplicate Page cache, no duplicate PageVersion store, no independent allocator, and no direct buffer eviction.**

## 2. Why a batch planner is the next useful system step

GMMR 2.0.1 already has a bounded streaming executor and a PageVersion-keyed device residency manager. Its current managed dispatch plans one map or reduction at a time. Its streaming map may reverse the scan direction for repeated dependency-free passes, but it does not jointly plan a declared sequence of heterogeneous requests.

The gap is therefore not “how to load a Page” or “how to execute a tile”. It is:

> Given several operations that must obey data/version dependencies, which legal operation order is expected to reuse the currently useful immutable PageVersions and reduce avoidable H2D movement?

A one-request-at-a-time policy cannot see the entire ready set. A batch planner can, without taking over execution.

## 3. Execution contract and correctness boundary

### 3.1 One Runtime still admits one compute task

GMMR v2.0 contract I-08 says one Runtime admits one compute task at a time. VABP does **not** add concurrent kernels, concurrent Runtime execution, or multi-stream scheduling. It reorders serial execution only.

### 3.2 Dependencies are explicit

VABP must not infer arbitrary data dependencies from Python callables or inspect operator internals.

Each task declares:
- the MemoryObjects it reads;
- the MemoryObjects it writes;
- optional explicit predecessor task IDs;
- its operator and bounded execution descriptor.

For tasks in one batch, the builder adds conservative write-order edges for tasks that touch the same object and at least one writes it. Explicit edges can add constraints but cannot remove required write-order constraints.

A read that must observe a preceding update must depend on that update (directly or transitively). An independent read uses the batch-admission snapshot.

### 3.3 Version binding

At batch admission:
1. Validate that all handles belong to the target Runtime and are open.
2. Capture one initial Snapshot per distinct input object.
3. Construct immutable task/version bindings for reads that refer to the initial state.
4. Execute tasks in topological order.
5. After a writer commits, publish its new Manifest normally; dependent tasks that read the updated state acquire a fresh Snapshot only after the dependency has completed.
6. Release all batch-owned Snapshots and leases on success or failure.

This preserves snapshot isolation and makes update visibility explicit. A task never silently switches versions halfway through its execution.

### 3.4 Commit is a visibility barrier

An update task is complete only after its existing GMMR transaction has committed. A dependent reader cannot start before that point. Failed update means dependent tasks are cancelled; already completed independent reads remain read-only and their results may be returned only under an explicitly documented partial-result policy. Initial implementation should use **fail-fast, no partial success result**.

## 4. Minimal task model

A task descriptor is immutable and declarative. The first implementation should support only existing map and reduce operations.

Conceptual shape:

```python
TaskSpec(
    task_id: str,
    kind: Literal["map", "reduce"],
    sources: tuple[MemoryHandle, ...],
    destination: MemoryHandle | None,
    operation: object,
    after: tuple[str, ...] = (),
    read_mode: Literal["batch_snapshot", "after_dependencies"] = "batch_snapshot",
)
```

Constraints:
- `task_id` is unique within the batch.
- `reduce` has exactly one source and no destination.
- `map` has one or more sources and optional destination.
- Handles must belong to the same Runtime.
- `after` may reference only tasks in the same batch.
- Cycles are rejected before any execution or resource reservation.
- A task cannot read its own not-yet-published output as if it were already committed.
- Unsupported custom operators continue to use the existing StreamingOperation contract; VABP does not invent a decomposition.

The public API name and stable/experimental status are intentionally not frozen in this design. Initial code should live under an experimental/internal namespace.

## 5. Version-aware working-set model

The unit of reuse is not a MemoryObject name and not a logical coordinate alone. It is the immutable PageVersion identity:

[
K = (	ext{runtime_id}, 	ext{page_version_id})
]

This is essential because the same logical Page coordinate can refer to different contents after a COW update.

For each task, the planner derives a conservative footprint from the task's bound Snapshot/Manifest and the operation's declared tile decomposition:
- input PageVersion IDs;
- output Page coordinates (new PageVersions are not known before execution);
- tile byte sizes;
- dependency constraints;
- estimated transfer bytes for input Pages not expected to be resident.

The planner may consult PageResidencyManager for observations, but it must treat residency as **advisory and time-sensitive**. It must not assume a replica remains resident until execution. The executor's normal lease/acquire path remains authoritative and handles eviction, allocation failure and upload.

Do not equate logical working-set bytes with actual DevicePool allocation bytes: GMMR also accounts for output buffers, workspace, alignment and temporary leases in AccessPlan. A task is admissible only if its existing AccessPlan says its minimum working set fits.

## 6. Scheduling policy

### 6.1 Feasible set

At each step, candidates are tasks whose predecessors have completed. The planner selects one ready task and repeats.

The planner may not violate:
- explicit DAG edges;
- conservative same-object write ordering;
- update commit barriers;
- snapshot binding rules.

### 6.2 Initial objective

The initial objective is deliberately small and interpretable:

[
C(pi) =
alpha cdot widehat{H2DBytes}(pi)
+ eta cdot widehat{EvictionRisk}(pi)
+ gamma cdot widehat{VersionPinBytes}(pi)
]

Where:
- `H2DBytes` estimates input PageVersion bytes that are not resident at the point a task is scheduled;
- `EvictionRisk` penalizes choosing a task whose footprint displaces Pages with near-term reuse;
- `VersionPinBytes` is the extra lifetime pressure caused by batch-held Snapshots, measured from unique reachable PageVersions rather than counting repeated references multiple times.

The first implementation should set `beta = 0` and `gamma = 0` unless their estimates are grounded by available metadata. Do not fabricate precision. Start with version-aware ready-task ordering and estimated H2D bytes; add more terms only when GMMR can measure them reliably.

### 6.3 Algorithm

Use a bounded look-ahead over the ready set:
1. Enumerate legal ready tasks.
2. Estimate incremental input bytes for each using current residency observations and PageVersion identity.
3. Choose the lowest-cost task; break ties deterministically by task ID.
4. Update the planner's simulated residency view using the chosen task footprint and the configured residency capacity.
5. Recompute the ready set after the task completes.

Look-ahead is optional and must be bounded by a small explicit parameter. If the search budget is exhausted, fall back to deterministic greedy ordering. Never delay execution indefinitely in pursuit of a better plan.

### 6.4 No promise of optimality

The policy is a heuristic. It must report:
- estimated transfer bytes;
- chosen order;
- scheduler time;
- candidate count / look-ahead nodes;
- fallback reason, if any.

Do not label the result “optimal” except for a separately solved small instance with a proven lower bound.

## 7. Integration points in GMMR

### Existing components to reuse

| Need | Existing GMMR component |
|---|---|
| Capture initial version | `MemoryHandle.snapshot()`, `Snapshot` |
| Resolve logical Page to immutable version | `MemoryHandle._resolve_page_version()` |
| Map task execution | `Runtime.map()` / `StreamingExecutor.transform()` |
| Reduce task execution | `Runtime.reduce()` / `StreamingExecutor.reduce()` |
| Publish update | Existing `Transaction` path inside streaming execution |
| Observe residency | `PageResidencyManager.get_replica()`, `stats()` |
| Enforce device capacity | `DevicePool`, `AccessPlan` |
| Preserve physical lifetime | `PageDeviceLease`, `PageLease`, Events |

### New modules proposed

```text
gmmr/
  planning/
    __init__.py
    task.py          # TaskSpec and BatchSpec
    dependency.py    # DAG validation and implicit write-order edges
    footprint.py    # PageVersion-aware task footprints
    vabp.py          # ready-set selection and bounded look-ahead
    report.py        # PlanReport and estimated-cost breakdown
```

Initial integration should add one internal entry point, conceptually:

```python
Runtime.execute_batch(tasks, planner="vabp")
```

Do not add a second execution engine. The batch executor calls the existing Runtime map/reduce paths one task at a time.

Before adding this entry point, one necessary refactor is to make streaming execution accept already-captured input Snapshots (or a small internal bound-input object) rather than always opening new snapshots internally. Keep that hook private until its ownership and cleanup contract is settled. Never pass a closed Snapshot or allow the executor to close a Snapshot it does not own.

## 8. What VABP must not do

- Must not mutate PageResidencyManager's LRU or remove replicas directly.
- Must not allocate DevicePool buffers during planning.
- Must not hold PageDeviceLeases while waiting for unrelated tasks.
- Must not hold one Snapshot for every task if several tasks share the same object/version.
- Must not pin old Snapshots across updates unless the task explicitly needs the old version.
- Must not execute arbitrary callbacks to “probe” memory use.
- Must not reorder dependent updates or reduction operations whose order changes numerical semantics.
- Must not change GMMR's Stable public API in the first integration patch.

## 9. Implementation sequence

### Step 1 — Internal planning model
Implement TaskSpec, BatchSpec, dependency validation, conservative write-order edges, cycle detection, and a PlanReport. No runtime execution changes.

### Step 2 — Version-aware footprint
Bind task reads to real Snapshots and PageVersion IDs. Use the existing PageResolver and descriptor logic. Add no independent metadata cache.

### Step 3 — Serial batch executor
Execute the plan through existing Runtime.map/reduce calls. Enforce commit barriers, fail-fast cancellation, and deterministic cleanup. This step requires a private “use caller-owned Snapshot” path in StreamingExecutor.

### Step 4 — Enable VABP by opt-in
Add an experimental planner option. Keep current Runtime.map/reduce behavior unchanged by default. If planning fails or the task graph is unsupported, fail before executing any task; do not silently change semantics.

### Step 5 — Promote only after correctness review
Only after ownership, snapshot, rollback, and resource-accounting contracts are reviewed should the feature be considered for a Stable API.

## 10. Acceptance criteria (not a new benchmark campaign)

This is an implementation checklist, not a request to repeat broad experiments:
- Cyclic dependencies rejected before any task starts.
- A dependent read observes the committed output of its writer.
- An independent read remains bound to its admission Snapshot.
- A failed writer prevents dependent tasks from running.
- Two tasks writing the same object have deterministic serialization.
- Planner never allocates GPU memory or mutates residency.
- Execution remains within existing AccessPlan / DevicePool limits.
- All batch-owned Snapshots and leases are released on every exit path.
- Existing Runtime.map/reduce behavior and stable API remain unchanged when VABP is not enabled.

## 11. Research claim to preserve

The contribution is not “a new LRU” and not “a new GPU memory manager”. The intended contribution is:

> A version-aware, dependency-constrained batch planner for mutable matrix-memory workloads, which schedules operations using immutable PageVersion reuse while leaving storage, execution, and lifetime correctness to the underlying runtime.

This claim must be narrowed if the implementation only orders whole operations and does not yet plan tile-level footprints. Do not claim tile-level optimal scheduling until tile-level plans are actually exposed to the planner.
