# VABP Step 5 — Whole-Batch AccessPlan Preflight

**Status:** Implemented on `research/vabp-runtime-integration`  
**Purpose:** Detect resource-infeasible tasks before the first batch transaction can commit.

## 1. Admission pass

`VABPExecutor.execute()` now runs three phases:

1. Bind admission Snapshots and compute the VABP task order.
2. Preflight every task with GMMR's existing `StreamingExecutor` and `AccessPlan`.
3. Only if all tasks pass, execute the selected order serially.

For each map task, preflight:
- binds source and destination descriptors;
- checks source/output shape and logical Page alignment;
- builds the depth-1 map AccessPlan;
- validates DevicePool, PageResidency, pageable Host, and pinned Host budgets;
- validates declared Tile dependency closure;
- accumulates the task's output storage and metadata upper bounds.

For each reduce task, preflight:
- builds the native reduce AccessPlan;
- validates DevicePool/PageResidency budgets;
- validates the pageable Host working-window requirement.

After all task plans are valid, the Runtime checks the aggregate storage and metadata requirements. These are checks, not reservations; the existing per-task GMMR checks remain in place in case external transactions consume capacity before a later task executes.

## 2. Admission record

The returned `BatchExecutionResult.admissions` maps each task ID to its `TaskAdmission`, including:
- the concrete operator instance used by execution;
- source and output descriptors;
- the exact GMMR `AccessPlan` used for admission.

Immediately before execution, VABP compares the actual bound descriptors with the preflight descriptors. If they changed, the task is rejected rather than executing against a stale resource plan.

## 3. Failure behavior

A task that cannot fit its AccessPlan now fails during preflight, before any task in the batch starts. This prevents a later, known resource-admission failure from leaving earlier updates committed.

This does not make the batch atomic. Runtime operator errors, data corruption, external transaction conflicts, or device failures can still occur after earlier tasks have committed. Those are reported through `BatchExecutionError` with the completed and committed task IDs.

## 4. Focused regression coverage

Added a two-task case where the first map fits but a later map's Page Tile cannot fit the fixed DevicePool. The batch is rejected before the first map commits; both matrices remain unchanged and all admission Snapshots are released.

Repository CI passed on Ubuntu and Windows, Python 3.10–3.13. The Ubuntu Python 3.12 run completed **346 tests, 2 skipped, 0 failures**. Lint, documentation, package build, and smoke checks passed.

## 5. Follow-on

The AccessPlan-ordered LRU model is implemented in [VABP Step 6](VABP_Step6_AccessPlan_LRU_Cost_Model.md). The next research question is whether the estimated savings translate into measured upload-byte reductions on realistic multi-object batches.
