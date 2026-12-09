"""Attribute resident execution traces without treating kernel time as HTTP latency."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

PREFIX = "memt.profile."


def union_us(intervals):
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("Negative trace duration")
        total += max(0, stop - max(start, end if end is not None else start))
        end = stop if end is None else max(end, stop)
    return total


def summarize(events):
    """Assign GPU operations through CUDA correlations and CPU annotation scopes.

    Summed GPU work counts each operation once, including overlap between streams.
    Busy time is the interval union. Neither quantity is end-to-end critical time.
    """
    complete = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) >= 0]
    threads = defaultdict(list)
    scopes = []
    for event in complete:
        if event.get("cat") in {"cpu_op", "user_annotation", "cuda_runtime", "cuda_driver"}:
            threads[event["pid"], event["tid"]].append(event)
        if event.get("cat") == "user_annotation" and event.get("name", "").startswith(PREFIX):
            scopes.append(event)
    owners, correlations = {}, defaultdict(set)
    cpu = defaultdict(list)
    cuda_calls = defaultdict(dict)
    for (pid, _), rows in threads.items():
        stack = []
        for event in sorted(rows, key=lambda e: (e["ts"], -e["dur"])):
            start, stop = event["ts"], event["ts"] + event["dur"]
            while stack and start >= stack[-1][0]:
                stack.pop()
            is_scope = event.get("name", "").startswith(PREFIX)
            if is_scope:
                stack.append((stop, event["name"][len(PREFIX):]))
                cpu[stack[-1][1]].append((start, stop))
            owner = stack[-1][1] if stack and stop <= stack[-1][0] else "backbone_or_other"
            external = event.get("args", {}).get("External id")
            if external is not None:
                owners[pid, external] = owner
            if event.get("cat") in {"cuda_runtime", "cuda_driver"}:
                correlation = event.get("args", {}).get("correlation")
                if correlation is not None:
                    correlations[correlation].add(owner)
                call = cuda_calls[owner].setdefault(event["name"], dict(operations=0, cpu_us=0.0))
                call["operations"] += 1
                call["cpu_us"] += event["dur"]
    by_external = defaultdict(set)
    for (_, external), owner in owners.items():
        by_external[external].add(owner)
    work, counts = defaultdict(float), defaultdict(int)
    kernels = defaultdict(float)
    intervals, attributed = [], 0
    transfers = defaultdict(lambda: dict(operations=0, bytes=0, gpu_work_us=0.0))
    for event in complete:
        category = event.get("cat", "")
        if category not in {"kernel", "gpu_memcpy", "gpu_memset"}:
            continue
        args = event.get("args", {})
        # Kineto CPU events use the OS PID; GPU events use the device as PID.
        external = args.get("External id")
        matching = correlations.get(args.get("correlation"), set())
        if not matching:
            matching = by_external.get(external, set())
        owner = next(iter(matching)) if len(matching) == 1 else "unattributed"
        attributed += owner != "unattributed"
        work[owner] += event["dur"]
        counts[owner] += 1
        intervals.append((event["ts"], event["ts"] + event["dur"]))
        kernels[owner, event["name"]] += event["dur"]
        if category == "gpu_memcpy":
            row = transfers[owner + ":" + event["name"]]
            row["operations"] += 1
            row["bytes"] += args.get("bytes", 0)
            row["gpu_work_us"] += event["dur"]
    total = sum(work.values())
    memory = sum(value for key, value in work.items()
                 if key not in {"backbone_or_other", "unattributed"}
                 and not key.startswith("native."))
    return dict(
        annotation_count=len(scopes), gpu_operations=sum(counts.values()),
        attribution_coverage=attributed / max(1, sum(counts.values())),
        gpu_work_us=total, gpu_busy_union_us=union_us(intervals),
        memory_gpu_work_fraction=memory / total if total else None,
        gpu_work_by_scope_us=dict(sorted(work.items())),
        cpu_scope_union_us={key: union_us(value) for key, value in sorted(cpu.items())},
        cpu_cuda_calls_by_scope=dict(cuda_calls),
        transfers=dict(transfers),
        top_kernels=[dict(scope=scope, name=name, gpu_work_us=value)
                     for (scope, name), value in sorted(kernels.items(), key=lambda p: -p[1])[:30]],
        limitations=["CPU scopes are inclusive: never sum parent and child scopes",
                      "GPU work is aggregate device operation duration, not HTTP latency or an Amdahl speedup bound",
                      "External GPU tasks can inflate kernel durations; shared runs are exploratory"],
    )


def read_trace(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return summarize(json.load(stream)["traceEvents"])
