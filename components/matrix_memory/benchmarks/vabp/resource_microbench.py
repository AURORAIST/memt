"""Measure actual CPU-backed resource observation and feasibility checking.

Setup and warmup are excluded. No CUDA timing or transfer claims.
"""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)
from memt_stack.matrix_memory.planning.live.resource_availability import observe_resources

from .runner import git_sha
from .schema import save_sample, summarize


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def measure(resident_pages, window, repeats=30, *, fragmented=False):
    if min(resident_pages, window, repeats) < 1:
        raise ValueError("positive counts required")
    page_bytes = 256
    elements = page_bytes // 4
    # Leave enough space for every resident input plus a candidate output.
    # Protected interleaved buffers in the fragmented case split reclaimable ranges.
    budget = ResourceBudget(device_bytes=(2 * resident_pages + 2) * page_bytes)
    descriptor = MatrixDescriptor("float32", ((resident_pages + window) * elements,),
                                  (elements,), LayoutDescriptor("microbench", (0,), 0))
    with Runtime.open(device="cpu", budget=budget) as rt:
        handle = rt.create_matrix(descriptor, np.zeros(descriptor.shape, dtype=np.float32))
        protected = []
        try:
            with handle.snapshot() as snapshot:
                for i in range(resident_pages):
                    with handle.lease_device_page((i,), snapshot=snapshot):
                        pass
                    if fragmented:
                        protected.append(rt.device_pool.allocate(page_bytes, owner="microbench"))
                plan = PageOutputPlan(rt, (BoundSource(handle, snapshot),), descriptor, Identity())
                # Mix warm and missing versions; build plans outside the timer.
                candidates = tuple(plan.tile((i % resident_pages if i % 2 == 0
                                              else resident_pages + i,)) for i in range(window))
                before = rt.device_residency.stats()
                if before.resident_pages != resident_pages:
                    raise RuntimeError("unexpected residency count")
                pool_before = rt.device_pool.stats()
                observation = observe_resources(rt.device_residency)
                for tile in candidates:
                    if observation.obstruction(tile, descriptor.dtype) is not None:
                        raise RuntimeError("unexpected blocked candidate")
                observation_ns, feasibility_ns = [], []
                for _ in range(repeats):
                    t0 = perf_counter_ns()
                    observation = observe_resources(rt.device_residency)
                    observation_ns.append(perf_counter_ns() - t0)
                    t0 = perf_counter_ns()
                    for tile in candidates:
                        if observation.obstruction(tile, descriptor.dtype) is not None:
                            raise RuntimeError("unexpected blocked candidate")
                    feasibility_ns.append(perf_counter_ns() - t0)
                if (rt.device_residency.stats() != before
                        or rt.device_pool.stats() != pool_before):
                    raise RuntimeError("observation changed live resources")
                return {"resident_pages": resident_pages, "window": window,
                        "page_bytes": page_bytes, "fragmented": fragmented,
                        "reclaimable_ranges": len(observation.reclaimable_ranges),
                        "observation_ns": observation_ns,
                        "feasibility_window_ns": feasibility_ns,
                        "observation_summary": summarize(observation_ns),
                        "feasibility_summary": summarize(feasibility_ns)}
        finally:
            for buffer in reversed(protected):
                buffer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, nargs="+", default=[64, 512, 2048, 4096])
    parser.add_argument("--windows", type=int, nargs="+", default=[2, 8, 16])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = {"git_sha": git_sha(), "backend": "cpu",
              "python": platform.python_version(), "platform": platform.platform(),
              "numpy": np.__version__, "samples": []}
    for pages in args.pages:
        for window in args.windows:
            for fragmented in (False, True):
                sample = measure(pages, window, args.repeats, fragmented=fragmented)
                result["samples"].append(sample)
                print(json.dumps({k: v for k, v in sample.items() if not k.endswith("_ns")}))
    save_sample(args.out, result)


if __name__ == "__main__":
    main()
