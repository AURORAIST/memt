"""Microbenchmark for page H2D / kernel / D2H overlap.

Runs one lane of synthetic Head Pages through four schedules:

* ``eager``    - H2D, kernel and D2H sequentially on one stream.
* ``graph``    - one captured graph per window slot, replayed with a bounded
                 queue so several pages can be in flight.
* ``pipeline`` - explicit H2D on a copy stream, kernel on a compute stream and
                 D2H on a second copy stream, one stream trio per slot.
* ``deep``     - one multi-stream graph replay per wave of ``slots`` pages,
                 so the whole wave's H2D is queued before any of its kernels
                 finish (whole-layer deep queue).

The workload keeps every page kernel busy long enough to expose overlap and
cycles a small set of pinned host pages so host preparation never dominates.
Use ``--analyze`` on an nsys SQLite export to recover the overlap ratios from
the ``bench:<mode>`` NVTX ranges.

Example:
    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none \
        -o /tmp/page_bench python scripts/bench/page_pipeline_overlap.py
    nsys export --type sqlite -o /tmp/page_bench.sqlite /tmp/page_bench.nsys-rep
    python scripts/bench/page_pipeline_overlap.py --analyze /tmp/page_bench.sqlite

``--cuda-graph-trace=node`` is required: with the default graph-level tracing the
replayed node kernels are not attributed to their own activities.
"""
from __future__ import annotations

import argparse
import bisect
import json
import sqlite3
import time

import numpy as np
import torch

from memt_stack.matrix_memory.planning.batch.page_graph_arena import (
    PageGraphKey,
    PageGraphSlot,
)

MODES = ("eager", "graph", "pipeline", "deep")


def _launch(iters):
    def launch(source, destination):
        destination.copy_(source)
        for _ in range(iters):
            destination.sin_()

    return launch


def _host_pages(shape, unique):
    pages = []
    for index in range(unique):
        data = np.random.default_rng(index).standard_normal(shape, dtype=np.float32)
        pages.append(torch.from_numpy(data).pin_memory())
    return pages


def _slots(count, device):
    return [torch.cuda.Stream(device=device) for _ in range(count)]


def run_eager(pages, host_pages, launch, device, buffers, slots):
    streams = _slots(slots, device)
    for index in range(pages):
        slot = index % slots
        stream = streams[slot]
        src, dst, host_out = buffers[slot]
        host = host_pages[index % len(host_pages)]
        with torch.cuda.stream(stream):
            src.copy_(host, non_blocking=True)
            launch(src, dst)
            host_out.copy_(dst, non_blocking=True)
    torch.cuda.synchronize(device)


def run_graph(slot, pages, host_pages, launch, device, slots):
    streams = _slots(slots, device)
    pending = []
    for index in range(pages):
        owner = index % slots
        host = host_pages[index % len(host_pages)].numpy()
        with torch.cuda.stream(streams[owner]):
            pending.append((owner, slot.submit(owner, 0, host, None, launch)))
        if len(pending) >= slots:
            _, item = pending.pop(0)
            slot.collect(item)
    for _, item in pending:
        slot.collect(item)
    torch.cuda.synchronize(device)


def run_pipeline(slot, pages, host_pages, launch, device, slots):
    streams = _slots(slots, device)
    done = []
    for index in range(pages):
        owner = index % slots
        host = host_pages[index % len(host_pages)].numpy()
        source, ready = slot.prefetch_page(owner, host, None, device)
        _, finished = slot.enqueue_page(
            owner, launch, source, ready, streams[owner], device)
        done.append(finished)
    for event in done:
        event.synchronize()
    torch.cuda.synchronize(device)


def run_deep(slot, pages, host_pages, launch, device, slots):
    """One multi-stream graph replay per wave, collected only after replay.

    All ``slots`` pages of a wave are prefetched into pinned host staging and
    then submitted with a single ``submit_batch``; the replay queues every
    page's H2D before the first page's kernel completes, which is what a
    whole-layer deep queue does in the production scheduler.
    """
    streams = _slots(slots, device)
    batch = []

    def flush():
        with torch.cuda.stream(streams[0]):
            for item in slot.submit_batch(batch):
                slot.collect(item)
        batch.clear()

    for index in range(pages):
        owner = index % slots
        batch.append((owner, 0, host_pages[index % len(host_pages)].numpy(), None, launch))
        if len(batch) >= slots:
            flush()
    if batch:
        flush()
    torch.cuda.synchronize(device)


def _buffers(shape, slots, device):
    return [
        (torch.empty(shape, device=device),
         torch.empty(shape, device=device),
         torch.empty(shape, pin_memory=True))
        for _ in range(slots)
    ]


def benchmark(args):
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    shape = (args.shape, args.shape)
    host_pages = _host_pages(shape, args.unique)
    launch = _launch(args.iters)
    key = PageGraphKey(
        runtime_id="bench", lane="bench", family="qwen",
        device_index=args.device, rows=args.shape, cols=args.shape,
        tokens=1, heads=1, head_cols=args.shape, fused=False,
    )
    slot = PageGraphSlot(key, max_graphs=args.slots + 1)
    results = {}
    runners = {
        "eager": lambda: run_eager(
            args.pages, host_pages, launch, device,
            _buffers(shape, args.slots, device), args.slots),
        "graph": lambda: run_graph(
            slot, args.pages, host_pages, launch, device, args.slots),
        "pipeline": lambda: run_pipeline(
            slot, args.pages, host_pages, launch, device, args.slots),
        "deep": lambda: run_deep(
            slot, args.pages, host_pages, launch, device, args.slots),
    }
    for mode in args.modes:
        torch.cuda.synchronize(device)
        torch.cuda.nvtx.range_push(f"bench:{mode}")
        started = time.perf_counter()
        runners[mode]()
        elapsed = (time.perf_counter() - started) * 1e3
        torch.cuda.nvtx.range_pop()
        results[mode] = {"ms": elapsed, "pages": args.pages}
        print(f"{mode:8s} {elapsed:9.2f} ms  "
              f"{elapsed / args.pages * 1e3:7.1f} us/page")
    results["graph_stats"] = {
        "captures": slot.captures,
        "replays": slot.replays,
        "fallbacks": slot.fallbacks,
    }
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(results, handle, indent=2)
    return results


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def measure(path):
    """Return per-mode window/kernel/copy statistics from an nsys SQLite export."""
    con = sqlite3.connect(path)
    rows = con.execute(
        "select text,start,end from NVTX_EVENTS where text like 'bench:%'"
    ).fetchall()
    if not rows:
        raise SystemExit("no bench:<mode> NVTX ranges in the trace")
    result = {}
    for text, start, end in rows:
        kernels = con.execute(
            "select start,end from CUPTI_ACTIVITY_KIND_KERNEL "
            "where end>start and start>=? and end<=?", (start, end)).fetchall()
        union = _union(kernels)
        starts = [item[0] for item in union]

        def covered(begin, finish):
            index = max(0, bisect.bisect_right(starts, begin) - 1)
            total = 0
            while index < len(union) and union[index][0] < finish:
                low, high = union[index]
                total += max(0, min(finish, high) - max(begin, low))
                index += 1
            return total

        def stats(kind):
            events = con.execute(
                "select start,end from CUPTI_ACTIVITY_KIND_MEMCPY "
                "where copyKind=? and start>=? and end<=?",
                (kind, start, end)).fetchall()
            total = sum(b - a for a, b in events)
            overlap = sum(covered(a, b) for a, b in events)
            return total, overlap

        h2d, h2d_ov = stats(1)
        d2h, d2h_ov = stats(2)
        result[text.split(":", 1)[1]] = {
            "window_ns": end - start,
            "kernel_busy_ns": sum(b - a for a, b in kernels),
            "kernel_union_ns": sum(b - a for a, b in union),
            "h2d_ns": h2d,
            "h2d_overlap_ns": h2d_ov,
            "d2h_ns": d2h,
            "d2h_overlap_ns": d2h_ov,
            "h2d_ratio": (h2d_ov / h2d) if h2d else 0.0,
            "d2h_ratio": (d2h_ov / d2h) if d2h else 0.0,
        }
    con.close()
    return result


def analyze(path):
    stats = measure(path)
    print(f"{'mode':10s} {'window':>9s} {'kern_busy':>10s} {'kern_union':>11s} "
          f"{'h2d':>8s} {'h2d_ov':>8s} {'h2d%':>6s} "
          f"{'d2h':>8s} {'d2h_ov':>8s} {'d2h%':>6s}")

    def ms(value):
        return value / 1e6

    for mode, row in stats.items():
        print(f"{mode:10s} {ms(row['window_ns']):9.1f} "
              f"{ms(row['kernel_busy_ns']):10.1f} "
              f"{ms(row['kernel_union_ns']):11.1f} "
              f"{ms(row['h2d_ns']):8.2f} {ms(row['h2d_overlap_ns']):8.2f} "
              f"{row['h2d_ratio']:6.3f} "
              f"{ms(row['d2h_ns']):8.2f} {ms(row['d2h_overlap_ns']):8.2f} "
              f"{row['d2h_ratio']:6.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze", type=str, help="nsys SQLite export to analyse")
    parser.add_argument("--pages", type=int, default=128)
    parser.add_argument("--shape", type=int, default=512)
    parser.add_argument("--iters", type=int, default=24)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--unique", type=int, default=8)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    if args.analyze:
        analyze(args.analyze)
        return
    if not torch.cuda.is_available():
        raise SystemExit("page pipeline benchmark requires CUDA")
    benchmark(args)


if __name__ == "__main__":
    main()
