"""Compare real Reader/Writer kernels across repeated LRU writeback and reload."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from checkpoint_fixture import load_memory_blocks
from residency_fixture import ResidencyFixture

from memt_stack.inference.runtime.residency.events import record_completion
from memt_stack.inference.runtime.residency.types import ResidencyRequest


def tensor_digest(tensor):
    host = tensor.detach().cpu().contiguous()
    if not torch.isfinite(host).all():
        raise RuntimeError("Nonfinite Reader/Writer regression output")
    return {
        "shape": list(host.shape),
        "dtype": str(host.dtype),
        "sha256": hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }


def run_arm(config, blocks, *, dynamic, state_layout="contiguous"):
    fixture = ResidencyFixture(
        {layer: config.state_shapes[layer] for layer in blocks},
        dynamic=dynamic,
        state_layout=state_layout,
    )
    results, bindings = {}, []
    rng = torch.Generator().manual_seed(91)
    phases = (
        (False, (0, 1)),
        (False, (0, 1)),
        (True, (1,)),
        (False, (2,)),
        (False, (1, 0)),
        (True, (2,)),
        (False, (0,)),
        (False, (2, 1)),
    )
    try:
        for phase, (commit, indices) in enumerate(phases):
            before = fixture.manager.metrics.snapshot()["counters"].copy()
            lease = fixture.manager.acquire(
                [ResidencyRequest(fixture.handles[i], commit) for i in indices]
            )
            if phase == 1 and fixture.manager.metrics.snapshot()["counters"].get(
                'memt_transfer_bytes_total{direction="h2d"}', 0
            ) != before.get('memt_transfer_bytes_total{direction="h2d"}', 0):
                raise RuntimeError("Warm query issued an unexpected H2D transfer")
            bindings.append(
                {
                    "phase": phase,
                    "write": commit,
                    "states": [
                        {
                            "id": state.handle.state_id,
                            "slot": state.physical.slot_id,
                            "generation": state.physical.generation,
                            "version": state.content_version,
                        }
                        for state in lease.states
                    ],
                }
            )
            operations = (
                [
                    fixture.registry.begin_write(state.handle, owner=lease.owner)
                    for state in lease.states
                ]
                if commit
                else []
            )
            try:
                lengths = [3 + index for index in range(len(indices))]
                hidden = torch.randn(
                    (sum(lengths), config.hidden_size), generator=rng
                ).to(device="cuda", dtype=torch.bfloat16)
                for layer, block in blocks.items():
                    if state_layout == "paged":
                        pages = fixture.gpu.page_table(
                            layer, tuple(s.physical.slot_id for s in lease.states)
                        )
                        if commit:
                            residual, final = block.packed_commit_pages(
                                hidden, pages, pages, lengths=lengths
                            )
                        else:
                            residual, final = block.packed_query_pages(
                                hidden, pages, lengths=lengths
                            )
                        if final is not None:
                            raise RuntimeError(
                                "Paged execution returned dense final state"
                            )
                    else:
                        states = torch.cat(
                            [
                                fixture.gpu.read_layer(state.physical.slot_id, layer)
                                for state in lease.states
                            ]
                        )
                        residual, final = block.packed(
                            hidden,
                            states,
                            lengths=lengths,
                            commit=commit,
                            write_states=states,
                        )
                        if commit:
                            for index, state in enumerate(lease.states):
                                fixture.gpu.write_layer(
                                    state.physical.slot_id,
                                    layer,
                                    final[index : index + 1],
                                )
                    results[f"phase={phase}/residual/{layer}"] = tensor_digest(residual)
                    for state in lease.states:
                        results[
                            f"phase={phase}/state={state.handle.state_id}/{layer}"
                        ] = tensor_digest(
                            fixture.gpu.read_layer(state.physical.slot_id, layer)
                        )
                for operation in operations:
                    fixture.registry.mark_commit_applied(
                        operation.handle, operation=operation
                    )
            finally:
                for operation in operations:
                    if fixture.registry.inspect(operation.handle).pending == operation:
                        fixture.registry.fail_write(operation.handle, operation)
                fixture.manager.release(lease, record_completion(fixture.gpu))
        # Force every logical object back through admission and compare its
        # complete latest payload, including dirty victims evicted earlier.
        for index, handle in enumerate(fixture.handles):
            lease = fixture.manager.acquire([ResidencyRequest(handle)])
            try:
                for layer in fixture.gpu.storage:
                    results[f"final/state={index}/{layer}"] = tensor_digest(
                        fixture.gpu.read_layer(lease.states[0].physical.slot_id, layer)
                    )
                results[f"final/version={index}"] = fixture.registry.inspect(
                    handle
                ).content_version
            finally:
                fixture.manager.release(lease, record_completion(fixture.gpu))
        counters = fixture.manager.metrics.snapshot()["counters"]
        if (
            dynamic
            and counters.get('memt_transfer_bytes_total{direction="d2h"}', 0) == 0
        ):
            raise RuntimeError("Regression did not exercise dirty page writeback")
        return results, bindings
    finally:
        fixture.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--state-layout", choices=("contiguous", "paged"), default="contiguous"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        config, blocks = load_memory_blocks(args.checkpoint)
        baseline, _ = run_arm(config, blocks, dynamic=False)
        dynamic, bindings = run_arm(
            config, blocks, dynamic=True, state_layout=args.state_layout
        )
    if dynamic != baseline:
        raise RuntimeError(
            "LRU residency changed Reader/Writer outputs or latest state"
        )
    report = {
        "passed": True,
        "logical_states": 3,
        "gpu_slots": 2,
        "state_layout": args.state_layout,
        "warm_query_h2d_bytes": 0,
        "layers": len(blocks),
        "exact_tensor_checks": sum(
            isinstance(value, dict) for value in dynamic.values()
        ),
        "baseline": baseline,
        "dynamic": dynamic,
        "bindings": bindings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Passed: {report['exact_tensor_checks']} Reader/Writer tensor checks with LRU reuse"
    )


if __name__ == "__main__":
    main()
