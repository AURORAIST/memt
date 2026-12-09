# VABP Step 6 — AccessPlan-Ordered LRU Cost Model

**Status:** Implemented on `research/vabp-runtime-integration`  
**Purpose:** Estimate transfer bytes using the same PageVersion access sequence and bounded residency behavior as GMMR's serial Tile executor.

## 1. Exact task access sequence

The cost model now consumes each task's preflighted `AccessPlan`:
- `AccessPlan.iter_tiles(reverse=False)` defines the Tile order;
- each Tile coordinate resolves to the exact immutable PageVersion for every source object;
- PageVersion identity is `(runtime_id, page_version_id)`, not merely object ID or Page coordinate;
- edge Pages use their actual valid-region byte length.

The bound VABP map path uses the same deterministic forward scan order. This avoids estimating one Tile order and executing another.

## 2. Read-only initial residency snapshot

`PageResidencyManager._lru_snapshot()` exposes an internal read-only list of valid resident PageVersions in oldest-to-newest LRU order, with byte lengths. VABP reads this state but never changes the real LRU or evicts a Page.

Unknown in-flight replicas and other DevicePool allocations are treated as opaque occupied bytes. The estimate may therefore overstate misses; it does not invent hits for resources whose identity or lifetime is unknown.

## 3. Simulated cache capacity

For each task, VABP derives an effective page-cache capacity from:
- the configured PageResidency capacity;
- DevicePool capacity;
- the task's AccessPlan transient output/workspace/alignment requirement;
- opaque DevicePool allocations already present.

The planner then simulates each Tile:
1. Reuse a matching resident PageVersion and move it to the simulated LRU tail.
2. Charge bytes for a PageVersion miss.
3. Evict only simulated, unpinned LRU entries when capacity is needed.
4. Keep all input Pages of the current Tile pinned during that Tile's simulated access.

This is a heuristic model, not a reservation and not a guarantee that runtime eviction will exactly match the estimate. GMMR remains the sole authority for real allocation, leases, events, and eviction.

## 4. Deferred versions

A task with `read_mode="after_dependencies"` still has no known PageVersion IDs at planning time. Its cold-byte estimate is charged, but the model does not add fictional PageVersion IDs to the simulated cache. The real Snapshot and PageVersion footprint are bound after predecessor commits.

## 5. Regression evidence

Added a fixed-capacity case:
- four 16-byte input Pages;
- a 64-byte DevicePool;
- one 16-byte output Tile buffer;
- two independent map tasks reading the same Snapshot into different destinations.

The transient output buffer leaves room for three cached input Pages. The second forward scan therefore reloads all four Pages. VABP estimates 128 transfer bytes, and the CPU DevicePool backend records eight uploads across the two maps.

Repository CI passed on Ubuntu and Windows, Python 3.10–3.13. The Ubuntu Python 3.12 run completed **347 tests, 2 skipped, 0 failures**. Lint, documentation, package build, and smoke checks passed.

## 6. Follow-on

The interleaved multi-object workload is recorded in [VABP Step 7](VABP_Step7_Interleaved_Workload_Evidence.md). It demonstrates one case where task reordering halves actual Page uploads. The next step is to connect VABP to a concrete memory adapter/workload and determine whether real task graphs expose enough PageVersion reuse to justify enabling it by default.
