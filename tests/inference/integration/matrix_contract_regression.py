"""Real CUDA A/B/C integration with one shared set of generic managers.

Run with PYTHONPATH=inference from the repository root. Results go to --output.
The native checkpoint comparison reuses state_batch_regression.py separately.
"""

import argparse
import json
from pathlib import Path

import torch

from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.pages import PageManager
from tests.inference.matrix.adapters import (
    Append,
    DynamicMatrixAdapter,
    FixedMatrixAdapter,
    LocalUpdate,
)


def run():
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pages = PageManager(
        {(3, 4): 48}, max_bytes=48 * 264 + 4096, device="cuda", scratch_bytes=4096
    )
    runtime = MatrixRuntime(pages)
    fixed = FixedMatrixAdapter((MatrixDescriptor("matrix", (5, 7), (3, 4)),))
    local = DynamicMatrixAdapter((5, 7), (3, 4))
    growing = DynamicMatrixAdapter((2, 7), (3, 4))
    inputs = {
        "a": torch.arange(35).view(5, 7).float(),
        "b": torch.ones(5, 7),
        "c": torch.ones(2, 7),
    }
    expected = {name: tensor.clone() for name, tensor in inputs.items()}
    managers = (id(runtime.pages), id(runtime.segments), id(runtime.transactions))
    try:
        for name, adapter in (("a", fixed), ("b", local), ("c", growing)):
            runtime.segments.create(name, adapter.contract, {"matrix": inputs[name]})
        for step in range(3):
            expected["a"].fill_(step + 2)
            runtime.execute("a", fixed, {"matrix": expected["a"]})
            runtime.execute(
                "b",
                local,
                LocalUpdate(
                    Region("matrix", 1, 3, 2, 5), torch.full((2, 3), float(step + 4))
                ),
            )
            expected["b"][1:3, 2:5] = step + 4
            extra = torch.full((1, 7), float(step + 7))
            runtime.execute("c", growing, Append(0, extra))
            expected["c"] = torch.cat((expected["c"], extra))
        runtime.segments.clone("b", "clone")
        for name in ("a", "b", "c"):
            with runtime.segments.snapshot(name) as snapshot:
                output = torch.empty(snapshot.descriptors["matrix"].shape)
                runtime.segments.read_into(
                    snapshot, snapshot.descriptors["matrix"].region, output
                )
                torch.testing.assert_close(output, expected[name], rtol=0, atol=0)
        sums = runtime.execute("a", fixed, None)
        assert sums == {"matrix": expected["a"].sum().item()}
        assert managers == (
            id(runtime.pages),
            id(runtime.segments),
            id(runtime.transactions),
        )
        torch.cuda.synchronize()
        report = dict(
            passed=True,
            device=torch.cuda.get_device_name(),
            cases=["full", "local", "append"],
            shared_managers=True,
            **pages.metrics(),
            declared_total_budget_bytes=pages.max_bytes,
            cuda_peak_delta_bytes=torch.cuda.max_memory_allocated() - before,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        if report["cuda_peak_delta_bytes"] > pages.max_bytes:
            raise RuntimeError(
                "Observed CUDA allocations exceed declared pool and scratch budget"
            )
    finally:
        for name in tuple(runtime.segments.active):
            runtime.segments.drop(name)
        pages.collect()
    if pages.records or pages.scratch_live:
        raise RuntimeError("Matrix integration retained pages or scratch")
    report["pages_after_close"] = len(pages.records)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    with torch.inference_mode():
        result = run()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Passed A/B/C on CUDA using shared page, segment and transaction managers")


if __name__ == "__main__":
    main()
