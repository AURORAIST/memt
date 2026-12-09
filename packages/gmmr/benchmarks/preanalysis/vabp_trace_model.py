"""Deterministic pre-analysis model for VABP ready-window locality.

This is a trace model, NOT a GMMR runtime benchmark. It models one input
PageVersion per Tile, equal-sized Pages, LRU residency, active in-flight input
leases, and the output allocations of the currently active pipeline slots.
It deliberately omits allocator fragmentation, real PageResidencyManager
transitions, CUDA Events, DMA timing, and Scratch/workspace footprints.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import OrderedDict, deque


def max_input_pages_at_full_depth(
    *, pool_pages: int, residency_pages: int, pipeline_depth: int,
    output_pages_per_slot: int = 1,
) -> int:
    """Maximum input Pages when all configured output slots are occupied."""
    return min(
        residency_pages,
        pool_pages - pipeline_depth * output_pages_per_slot,
    )


def _can_fit(
    references: tuple[int, ...],
    cache: OrderedDict[int, int],
    pending_count: int,
    *,
    pool_pages: int,
    residency_pages: int,
    output_pages_per_slot: int,
) -> bool:
    """Check whether a candidate fits after reclaiming unrelated inactive Pages."""
    required = set(references)
    projected_inputs = len(cache) + sum(version not in cache for version in required)
    projected_outputs = (pending_count + 1) * output_pages_per_slot
    evictable = [
        version for version, active in cache.items()
        if active == 0 and version not in required
    ]
    while (
        projected_inputs > residency_pages
        or projected_inputs + projected_outputs > pool_pages
    ):
        if not evictable:
            return False
        evictable.pop(0)  # LRU order
        projected_inputs -= 1
    return True


def _make_room(
    references: tuple[int, ...],
    cache: OrderedDict[int, int],
    pending: deque[tuple[int, ...]],
    *,
    pool_pages: int,
    residency_pages: int,
    output_pages_per_slot: int,
) -> bool:
    """Evict LRU inactive, non-required Pages until inputs plus output fit."""
    required = set(references)
    missing = sum(version not in cache for version in required)
    while (
        len(cache) + missing > residency_pages
        or len(cache) + missing
        + (len(pending) + 1) * output_pages_per_slot > pool_pages
    ):
        victim = next(
            (
                version for version, active in cache.items()
                if active == 0 and version not in required
            ),
            None,
        )
        if victim is None:
            return False
        del cache[victim]
        missing = sum(version not in cache for version in required)
    return True


def fifo_uploads(
    trace: list[tuple[int, ...]], *, pool_pages: int, residency_pages: int,
    pipeline_depth: int, output_pages_per_slot: int = 1,
) -> int:
    """Count cold PageVersion materializations in declaration order."""
    cache: OrderedDict[int, int] = OrderedDict()
    pending: deque[tuple[int, ...]] = deque()
    uploads = 0

    def retire_oldest() -> None:
        versions = pending.popleft()
        for version in versions:
            cache[version] -= 1
            cache.move_to_end(version)

    for references in trace:
        versions = tuple(dict.fromkeys(references))
        while not _make_room(
            versions, cache, pending,
            pool_pages=pool_pages,
            residency_pages=residency_pages,
            output_pages_per_slot=output_pages_per_slot,
        ):
            if not pending:
                raise RuntimeError("FIFO Tile cannot fit in the modeled resource state")
            retire_oldest()

        for version in versions:
            if version not in cache:
                cache[version] = 0
                uploads += 1
            cache[version] += 1
            cache.move_to_end(version)

        pending.append(versions)
        if len(pending) >= pipeline_depth:
            retire_oldest()

    while pending:
        retire_oldest()
    return uploads


def vabp_uploads(
    trace: list[tuple[int, ...]], *, pool_pages: int, residency_pages: int,
    ready_window: int, pipeline_depth: int, page_bytes: int = 1 << 20,
    output_pages_per_slot: int = 1,
) -> dict:
    """Model min-missing-bytes selection against a dynamic live resource state.

    VALID and UPLOADING PageVersions both count as available. Output occupancy
    changes with the number of active flights: at a depth-2 selector decision,
    one prior flight may remain, so a transient extra inactive Page can be
    visible even though it cannot all remain resident after the next launch.
    Ties preserve current ready-window order.
    """
    if ready_window <= 0 or pipeline_depth not in (1, 2):
        raise ValueError("invalid scheduler parameters")

    cache: OrderedDict[int, int] = OrderedDict()
    pending: deque[tuple[int, ...]] = deque()
    ready: deque[tuple[int, tuple[int, ...]]] = deque()
    source = iter(enumerate(trace))
    for _ in range(min(ready_window, len(trace))):
        ready.append(next(source))

    uploads = 0
    selected_indices = []
    blocked_replans = 0

    def retire_oldest() -> None:
        versions = pending.popleft()
        for version in versions:
            cache[version] -= 1
            cache.move_to_end(version)

    while ready:
        eligible = []
        for item in ready:
            references = tuple(dict.fromkeys(item[1]))
            if _can_fit(
                references, cache, len(pending),
                pool_pages=pool_pages,
                residency_pages=residency_pages,
                output_pages_per_slot=output_pages_per_slot,
            ):
                eligible.append(item)

        if not eligible:
            if pending:
                retire_oldest()
                blocked_replans += 1
                continue
            raise RuntimeError("all candidates in the current ready window are blocked")

        def score(item):
            unique = tuple(dict.fromkeys(item[1]))
            return (
                sum(page_bytes for version in unique if version not in cache),
                item[0],
            )

        chosen = min(eligible, key=score)
        index, references = chosen
        versions = tuple(dict.fromkeys(references))

        while not _make_room(
            versions, cache, pending,
            pool_pages=pool_pages,
            residency_pages=residency_pages,
            output_pages_per_slot=output_pages_per_slot,
        ):
            if not pending:
                raise RuntimeError("selected Tile cannot fit after observation")
            retire_oldest()
            blocked_replans += 1

        for version in versions:
            if version not in cache:
                cache[version] = 0
                uploads += 1
            cache[version] += 1
            cache.move_to_end(version)

        pending.append(versions)
        selected_indices.append(index)
        ready.remove(chosen)
        try:
            ready.append(next(source))
        except StopIteration:
            pass

        if len(pending) >= pipeline_depth:
            retire_oldest()

    while pending:
        retire_oldest()

    return {
        "uploads": uploads,
        "selected_indices": selected_indices,
        "blocked_replans": blocked_replans,
        "selection_changed_order": selected_indices != list(range(len(trace))),
    }


def build_traces(tile_count: int, seed: int) -> dict[str, list[tuple[int, ...]]]:
    if tile_count % 4:
        raise ValueError("tile_count must be divisible by four")
    grouped = [
        (version,)
        for version in range(4)
        for _ in range(tile_count // 4)
    ]
    rng = random.Random(seed)
    return {
        "cyclic": [(index % 4,) for index in range(tile_count)],
        "grouped": grouped,
        "random4": [(rng.randrange(4),) for _ in range(tile_count)],
        "unique": [(index,) for index in range(tile_count)],
    }


def run_model(
    *, tile_count: int = 64, seed: int = 20261207,
    pool_pages: int = 4, residency_pages: int = 3,
    windows: tuple[int, ...] = (2, 4, 8, 16),
) -> dict:
    traces = build_traces(tile_count, seed)
    rows = []
    full_depth_capacity = {}

    for depth in (1, 2):
        capacity = max_input_pages_at_full_depth(
            pool_pages=pool_pages,
            residency_pages=residency_pages,
            pipeline_depth=depth,
        )
        full_depth_capacity[str(depth)] = capacity
        for window in windows:
            for name, trace in traces.items():
                fifo = fifo_uploads(
                    trace, pool_pages=pool_pages,
                    residency_pages=residency_pages, pipeline_depth=depth,
                )
                live = vabp_uploads(
                    trace, pool_pages=pool_pages,
                    residency_pages=residency_pages, ready_window=window,
                    pipeline_depth=depth,
                )
                rows.append({
                    "pipeline_depth": depth,
                    "max_input_pages_at_full_depth": capacity,
                    "ready_window": window,
                    "pattern": name,
                    "fifo_uploads": fifo,
                    "vabp_uploads": live["uploads"],
                    "upload_reduction_percent": round(
                        100 * (fifo - live["uploads"]) / fifo, 1
                    ) if fifo else 0.0,
                    "blocked_replans": live["blocked_replans"],
                    "selection_changed_order": live["selection_changed_order"],
                })

    fit_pool_pages, fit_residency_pages = 6, 4
    fit_capacity = {
        str(depth): max_input_pages_at_full_depth(
            pool_pages=fit_pool_pages,
            residency_pages=fit_residency_pages,
            pipeline_depth=depth,
        )
        for depth in (1, 2)
    }
    fit_rows = []
    for depth in (1, 2):
        trace = traces["cyclic"]
        fifo = fifo_uploads(
            trace, pool_pages=fit_pool_pages,
            residency_pages=fit_residency_pages, pipeline_depth=depth,
        )
        live = vabp_uploads(
            trace, pool_pages=fit_pool_pages,
            residency_pages=fit_residency_pages,
            ready_window=8, pipeline_depth=depth,
        )
        fit_rows.append({
            "pipeline_depth": depth,
            "max_input_pages_at_full_depth": fit_capacity[str(depth)],
            "ready_window": 8,
            "pattern": "cyclic_hotset_fits",
            "fifo_uploads": fifo,
            "vabp_uploads": live["uploads"],
        })

    lookup = {
        (row["pipeline_depth"], row["ready_window"], row["pattern"]): row
        for row in rows
    }
    assert lookup[(1, 8, "cyclic")]["vabp_uploads"] == 6
    assert lookup[(2, 8, "cyclic")]["vabp_uploads"] == 10
    assert lookup[(2, 2, "cyclic")]["vabp_uploads"] == 64
    assert all(
        row["fifo_uploads"] == row["vabp_uploads"] == 4
        for row in rows if row["pattern"] == "grouped"
    )
    assert all(
        row["fifo_uploads"] == row["vabp_uploads"] == tile_count
        for row in rows if row["pattern"] == "unique"
    )
    assert all(
        row["fifo_uploads"] == row["vabp_uploads"] == 4
        for row in fit_rows
    )

    return {
        "schema": 2,
        "kind": "preanalysis_trace_model",
        "not_gmmr_runtime_validation": True,
        "assumptions": {
            "tile_count": tile_count,
            "page_bytes": 1 << 20,
            "input_pages_per_tile": 1,
            "output_pages_per_inflight_slot": 1,
            "pool_pages": pool_pages,
            "residency_pages": residency_pages,
            "max_input_pages_at_full_depth": full_depth_capacity,
            "pipeline_depths": [1, 2],
            "ready_windows": list(windows),
            "random_seed": seed,
            "selection": "minimum missing PageVersion bytes; ready-order tie break",
            "residency": "LRU; VALID and UPLOADING versions both count as available",
            "output_occupancy": "dynamic; one output slot per active in-flight Tile",
        },
        "traces": {
            name: [references[0] for references in trace]
            for name, trace in traces.items()
        },
        "rows": rows,
        "capacity_fit_control": {
            "pool_pages": fit_pool_pages,
            "residency_pages": fit_residency_pages,
            "max_input_pages_at_full_depth": fit_capacity,
            "rows": fit_rows,
        },
        "limitations": [
            "Does not execute GMMR or CUDA.",
            "Does not model actual DevicePool allocation offsets or fragmentation.",
            "Does not model multiple input Pages with unequal sizes, variable Tile footprints, Scratch, or workspace.",
            "Does not model physical DMA, Events, kernel duration, or wall-clock time.",
            "Assumes uniform Page sizes and one output Page per in-flight slot.",
            "Does not model the current all-blocked-window/future-feasible-Tile limitation.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--pool-pages", type=int, default=4)
    parser.add_argument("--residency-pages", type=int, default=3)
    parser.add_argument("--windows", default="2,4,8,16")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    report = run_model(
        tile_count=args.tiles,
        seed=args.seed,
        pool_pages=args.pool_pages,
        residency_pages=args.residency_pages,
        windows=tuple(int(item) for item in args.windows.split(",") if item),
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        from pathlib import Path
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote {path}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
