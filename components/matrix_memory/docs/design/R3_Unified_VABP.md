# R3.1 — Unified VABP execution foundation

## Baseline
Merge R2 (173cb7f9cc1384037e74c04f114139c7bd16872b) and existing VABP
(bdd788ec9561ba5e961ff2c2f6a2b8aa48aaa8a4). Their common ancestor is
b06f0735c9077a6a792b534f2265d953c1bf9138. The 19 changed VABP paths are
disjoint from the other branch's changed blobs. Both histories and the
main snapshot-store change are preserved. No main update.

## R3.1 implementation
Reuse the existing VABP ready-set selection rule and R2 Page executor.
execute_live_page_plan is explicitly for independent full-output-Page
kernels on frozen inputs. Resolve at most ready_window pending Tiles, look
up actual VALID resident PageVersion IDs, select minimum missing input
bytes, tie-break by declaration order, execute and refresh from actual
residency. Each output Page is staged in the existing transaction.
No simulated residency is installed, no new allocator, no early commit.
The bound is on ready-tile count, not all planner metadata or total process
memory. Full preflight precedes execution and the normal allocator remains
the final capacity authority. Report estimates and actual manager counters
separately. Observed upload bytes are global manager-counter deltas under
the serial ownership assumption, not a guarantee that prediction is exact.
A failure poisons the transaction and ordinary rollback discards candidates.
Read/write semantics and independent callbacks are trusted declarations.

## Deliberate exclusions
Do not reorder MemT heads: its monotonic scratch-phase plan and normalization
are tied to declaration order. Do not assume that earlier batch-level
TaskSpec can directly express all region or pipeline operations. The
existing map/reduce batch executor and new Page executor coexist; arbitrary
DAG, deferred version binding across this new route, and joint asynchronous
scheduling are not implemented. A greedy cold-byte estimate is a baseline,
not established research novelty or measured speedup.

## Acceptance gate before further performance features
Use Python 3.11+ (new experimental paths use exception groups/add_note).
Keep these exact GMMR and MemT branches separate from main.
1. GMMR: install editable with dev dependencies and pytest; run
   `python -m pytest tests -q` once. Require zero unexpected failures and
   report all skips; optional GPU cases on CPU are not GPU validation.
2. MemT: use its existing inference environment and the merged GMMR install.
   Pin MemT to 769bc7e4f8cace1b545acbe67313bb0a7e7b5d1e. From inference run
   `python -m pytest tests/matrix/test_matrix_memory_backend.py tests/matrix/test_matrix_memory_adapter.py tests/state/test_state_external_registry.py tests/state/test_state_external_storage.py tests/state/test_matrix_memory_forward.py -q`.
   Missing GMMR must not count as successful integration.
3. Real CUDA: run focused candidate, page executor/pipeline and compute-scope
   validation, then compare native MemT Query/Commit against the original
   packed path on the same weights/inputs and initial states, separately
   for Qwen/DeepSeek. Check every layer's state, residual, multiple Commit
   receipts, abort and publish. Report numeric errors and tolerances before
   accepting. Use fixed 1 GiB managed pool and a larger-than-pool generic
   state where legal. Record actual pool peak and upload counters; external
   allocator reservations are distinct, not a total-HBM guarantee.
   Existing tests are not sufficient to establish full native model
   conformance; a real-model parity harness and CUDA run remain required.
4. Only after the above passes proceed to R3.2: version-aware task/tile
   dependency integration, resource lifetime-aware legal scheduling,
   and comparison against identical kernels in declared-order execution.

Current state: code merge and R3.1 implementation committed. No complete
execution result obtained; local sandbox lacks both packages and DNS access
to GitHub. No new GPU experiment or performance claim.
