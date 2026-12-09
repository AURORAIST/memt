# R3.2c — Hierarchical live task and Tile scheduling

## Scope and policy
All-Page batches without a custom planner now default to live task selection with an 8-task window. Use VABPExecutor(runtime, live_task_window=None) or execute_batch(..., live_task_window=None) for the R3.2b dependency-only baseline. Mixed map/reduce/Page batches and explicit planners retain their previous behavior. Keep static dependency-cycle and completeness validation before any publication. The conservative dependency graph is unchanged.

After each successful task publication, select from the first window dependency-ready task IDs in sorted order. Score each candidate by the unique missing input PageVersion bytes in its declaration-order Tile prefix (length equal to PageTaskOperation.ready_window). Candidate snapshots are captured from BatchBindings or after-dependencies current snapshots, then closed; no prefetch, GPU allocation, or speculative version creation. Dispatch recaptures snapshots, validates descriptors, and uses the existing live Tile executor and transaction. Scores are advisory under external direct writes; the selected source manifest IDs in LiveTaskChoice and actual source IDs in PageTaskResult are separately visible. The normal allocator and transaction CAS remain authoritative. Task kernels and policies are trusted to obey declared semantics and have no undeclared externally visible effects.

LiveTaskReport records actual selection order, scored/ready counts, chosen prefix missing bytes, source manifests and selection time. PlanReport.order reflects executed order; its estimated_transfer_bytes is 0 (no total transfer estimate), explicitly noted in fallback_reason. Per-task LivePageReport records observed uploads, not prefix-cost estimates. Metadata scoring is bounded by task/tile windows and their footprints; scanning the ready graph, initial full preflight, retained snapshots and reports still have batch-size overhead. No assertion of a global optimal schedule or a total HBM guarantee.

## Verification
Local CPU only: recovered CI dist a6d5061; reconstructed changed R3.2b runtime files with exact repository Git blob hashes. Restored test_deferred_page_tasks.py with exact original hash before updating its expected default policy.
Python 3.13.5, torch 2.10.0+cpu, CUDA unavailable.
  python -m pytest -q tests/planning tests/test_standalone_runtime.py tests/test_performance.py tests/test_cli_smoke.py
24 passed, 1 skipped in 3.19s. tests/planning here contains the five new and two restored tests, not the entire repository nested test tree. python -m compileall -q gmmr passed.
The warm/cold example uses a 128-byte CPU-backed DevicePool, 8-byte pages. Actual order b-warm, c-next, a-cold; selected prefix misses 0,0,8 bytes and c-next observed zero input upload. New manifest after predecessor publication is not confused with a warm old version. Bounds, baseline/custom/mixed paths, cycles, failure and historical snapshots checked. Not a performance benchmark or native CUDA validation.

Remaining: full CPU suite, actual CUDA and MemT native parity; resource-lifetime aware joint scheduling and async execution not implemented. No new remote CI requested.
