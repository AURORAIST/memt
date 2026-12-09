# VABP Step 3 — Serial Batch Execution Through GMMR

**Status:** Implemented on `research/vabp-runtime-integration`  
**Execution model:** Serial tasks, existing GMMR streaming executors, per-task commits  
**Public API status:** Experimental under `memt_stack.matrix_memory.planning`; no Stable API changes.

## 1. Entry point

```python
from memt_stack.matrix_memory.planning import BatchSpec, TaskSpec, execute_batch

result = execute_batch(runtime, batch)
```

The Runtime is supplied explicitly. VABP does not add `Runtime.execute_batch` to the frozen 2.0 API.

## 2. Snapshot binding and lifetime

- `BatchBindings` captures one admission Snapshot per distinct source MemoryObject used by `batch_snapshot` tasks.
- All source Snapshots are captured while holding the Runtime metadata lock.
- The same object referenced by multiple tasks reuses the same Snapshot.
- `release_task(task_id)` decrements the remaining-reader count and releases an admission Snapshot after its final task completes.
- `after_dependencies` tasks do not reuse the admission Snapshot. They open a fresh Snapshot only when the task becomes ready, after its predecessors have committed.
- If an in-place update follows an earlier in-batch write to the same object, it must use `read_mode="after_dependencies"`; stale in-place updates are rejected before the first task executes.

This preserves the distinction between “read the batch's original version” and “read the version published by my predecessors”.

## 3. Execution path

1. Bind the batch and capture immutable PageVersion footprints.
2. Build a dependency-constrained order with VABP.
3. Hold the Runtime's reentrant execution lock for the serial batch.
4. For each task, bind the appropriate source Snapshots and destination Snapshot.
5. Delegate map/reduce to the existing `core.managed.execute_map/execute_reduce` paths and `StreamingExecutor`.
6. Let GMMR acquire Page/Device leases, move data, execute Tiles, and publish map output through its existing Transaction/CAS path.
7. Treat a successful map commit as the visibility barrier for successor tasks.
8. Release per-task Snapshots and return results plus the plan report.

Private `StreamingExecutor._transform_bound()` and `_reduce_bound()` entry points accept caller-owned Snapshots. They validate ownership but never close those Snapshots.

## 4. Failure semantics

A batch is **not** an atomic multi-task transaction.

If task N fails:
- task N's existing GMMR transaction follows its normal rollback/commit rules;
- later tasks are not started;
- earlier successful commits remain published;
- `BatchExecutionError` reports the failed task, completed tasks, committed tasks, completed results, and original cause.

This is intentional. Atomic publication across multiple MemoryObjects remains the responsibility of GMMR's existing GroupTransaction model and is not silently implied by VABP.

## 5. Initial execution boundary

The first executor deliberately supports:
- existing map and reduce operators;
- aligned, complete logical Page Tiles;
- sequential task execution;
- the existing GMMR DevicePool and PageResidencyManager.

It does not yet support:
- region/sub-Page task declarations;
- non-native region fallback with caller-owned Snapshots;
- inter-task concurrent execution;
- overlapped H2D/compute within VABP tasks;
- all-or-nothing atomicity for an entire batch.

The restrictions are explicit and fail before a task is partially executed whenever the native plan is inadmissible.

## 6. Focused regression coverage

The tests cover:
- two read tasks sharing one admission Snapshot and releasing it after final use;
- a writer's commit becoming visible to an `after_dependencies` reader;
- sequential in-place updates binding a fresh Snapshot after each commit;
- failure reporting when an earlier task has already committed;
- rejecting stale in-place update modes before any commit.

Repository CI passed on Ubuntu and Windows with Python 3.10–3.13. The Ubuntu Python 3.12 run completed **344 tests, 2 skipped, 0 failures**. Lint, byte-compilation, docs, package build, and smoke checks also passed.

## 7. Next design step

Before adding more scheduling heuristics, connect task footprints to the actual execution plan:
- derive page/tile working sets from GMMR's `AccessPlan`;
- model capacity pressure and eviction effects rather than assuming every selected Page stays resident;
- then consider explicit region-level access declarations where a concrete workload needs partial-matrix reads.

Do not add a new cache manager or duplicate GMMR's physical allocator.
