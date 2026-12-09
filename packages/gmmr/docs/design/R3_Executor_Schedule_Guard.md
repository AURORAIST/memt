# R3 acceptance: executor schedule guard

## Evidence
Recovered runtime source from successful dist artifact 16035093136, run 47765165869, baseline a6d5061. Direct Git clone remains DNS-blocked. Source distribution does not include the complete nested test tree. Restored the three focused test files from 4b5a6d4, verifying Git blob hashes. Python 3.13.5, torch 2.10.0+cpu, CUDA unavailable. Scratch and live Page regressions: 8 passed in 0.20s.

## Correctness defect
VABPExecutor accepted custom PlanReport orders without checking completeness or dependency legality. Reproduced omitted/duplicate/unknown/reversed tasks and reversed explicit dependency. Invalid schedules could commit earlier writes or return incomplete success. Tests failed before patch. Added independent executor-side validation against the existing canonical conservative dependency graph before execution. No change to planner policy, allocator or transaction semantics. Valid serial order and deferred input capture are preserved; batch remains fail-fast, not batch-atomic. Planner callbacks are still trusted not to mutate runtime state.

After patch: python -m pytest -q tests/execution/test_compute_scope.py tests/execution/test_scratch_lifetime.py tests/planning/test_live_pages.py tests/planning/test_plan_validation.py
10 passed, 4 subtests passed in 0.14s.
Tested blobs: executor f3450f3c93e2636a28fcdbab312281873bb93982; new test 50f607ad01522b5683d8d520e6dbb2c82e75f7cb.

## Next integration boundary
TaskSpec/BatchBindings already distinguish batch_snapshot from after_dependencies. VABPExecutor currently binds deferred reads at dispatch, but the offline cost model only estimates them; PageOutputPlan already consumes frozen BoundSource values; live_pages selects within one transaction. R3.2 should bind deferred PageVersions only after predecessor publication, retain exact snapshot ownership through stage/commit, and reuse PageOutputPlan and the actual residency manager. Do not treat old offline footprints as actual post-commit versions. Start with serial tasks and independent full-output tiles, preserving explicit and inferred dependencies. Keep resource admission and allocator as final authority. No asynchronous features or MemT head reordering yet.

Full repository CPU, real CUDA and native MemT parity remain outstanding. No remote CI requested.
