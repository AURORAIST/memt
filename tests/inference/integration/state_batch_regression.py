"""Exact GPU batch regression using a local dense Qwen3.5 memory checkpoint.

Select the before/after implementation with PYTHONPATH. This isolated harness
recognizes the pre-R0 internal API only to record its reference outputs. Real
Reader/Writer kernels run on fixed hidden rows, including mixed query/commit
batches, a partial WY tile, multiple layers, slot reads and padded decode.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from checkpoint_fixture import load_memory_blocks

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.execution.memory_graph import MemoryDecodeGraph
from memt_stack.inference.runtime.state.paged import PagedStatePool


class Mode:
    def __init__(self, decode):
        self.decode = decode

    def is_idle(self):
        return False

    def is_decode(self):
        return self.decode

    def is_extend(self):
        return not self.decode


def run(
    checkpoint,
    *,
    state_layout="paged",
    eager_only=False,
    measurements=None,
    matrix_hbm_bytes=0,
    matrix_host_bytes=0,
    matrix_window_bytes=0,
    matrix_buffers=1,
):
    torch.set_num_threads(4)
    config, blocks = load_memory_blocks(checkpoint)
    layers = tuple(blocks)
    result = {}
    for cache in (False, True):
        for read, padded in ((False, False), (True, False), (True, True)):
            arm = f"cache={int(cache)},slots={int(read)},padded={int(padded)}"
            rng = torch.Generator().manual_seed(42)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            runtime = MemoryRuntime(
                PagedStatePool(
                    {layer: config.state_shapes[layer] for layer in layers},
                    max_sessions_per_rank=3,
                    max_inflight_commits_per_rank=1,
                    device="cuda",
                    backend_layout=state_layout,
                    gpu_slots=4,
                    matrix_hbm_bytes=matrix_hbm_bytes,
                    matrix_host_bytes=matrix_host_bytes,
                    matrix_window_bytes=matrix_window_bytes,
                    matrix_buffers=matrix_buffers,
                ),
            )
            runtime.metadata_cache, runtime.slot_read, runtime.padded_decode_query = (
                cache,
                read,
                padded,
            )
            sessions = runtime.worker_sessions
            logical = hasattr(sessions, "states")

            def published_slot(name):
                if logical:
                    sessions.states.materialize(sessions.sessions[name])
                    return sessions.states.resolve(
                        sessions.sessions[name]
                    ).physical.slot_id
                return sessions.pool.sessions[name]

            def candidate_slot():
                transaction = sessions.transactions["a"]
                if logical:
                    return sessions.states.resolve(
                        transaction.candidate
                    ).physical.slot_id
                return transaction.slot

            def record(name, tensor):
                host = tensor.detach().cpu().contiguous()
                if not torch.isfinite(host).all():
                    raise RuntimeError(f"Nonfinite result: {arm}/{name}")
                result[f"{arm}/{name}"] = {
                    "shape": list(host.shape),
                    "dtype": str(host.dtype),
                    "sha256": hashlib.sha256(
                        host.view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                }

            for name in ("a", "b", "c"):
                sessions.create(name)
                for layer in layers:
                    runtime.pool.write_layer(
                        published_slot(name),
                        layer,
                        torch.randn(config.state_shapes[layer], generator=rng) * 0.01,
                    )
            sessions.begin("a", "t")

            def forward(label, names, lengths, *, decode=False, padding=0):
                rids = []
                for n, (name, length) in enumerate(zip(names, lengths, strict=True)):
                    if name is None:
                        rids.append("retired")
                        continue
                    commit = name == "a" and not decode
                    rid = (
                        f"memt|{name}|commit:{length}|{label}{n}"
                        if commit
                        else f"memt|{name}|query|{label}{n}"
                    )
                    sessions.prepare(rid, "t" if commit else None)
                    rids.append(rid)
                batch = SimpleNamespace(
                    rids=rids,
                    forward_mode=Mode(decode),
                    extend_seq_lens_cpu=lengths,
                    extend_prefix_lens_cpu=[0] * len(names),
                )
                runtime.begin(batch)
                hidden = torch.randn(
                    (sum(lengths) + padding, config.hidden_size), generator=rng
                ).to(device="cuda", dtype=torch.bfloat16)
                for layer in layers:
                    output = hidden.new_empty((len(hidden), blocks[layer].value_dim))
                    runtime.run_layer(layer, hidden, output, blocks[layer])
                    record(f"{label}/residual/{layer}", output)
                runtime.finish(True)
                for name in ("a", "b", "c"):
                    sessions.fence(name)
                for layer in runtime.pool.storage:
                    record(
                        f"{label}/candidate/{layer}",
                        runtime.pool.read_layer(candidate_slot(), layer),
                    )
                    record(
                        f"{label}/published/{layer}",
                        runtime.pool.read_layer(published_slot("a"), layer),
                    )

            forward("mixed", ["c", None, "a", "b"], [3, 2, 5, 1])
            forward("partial", ["b", "a", "c"], [2, 65, 1])
            forward(
                "decode", ["c", None, "a", "b"], [1, 1, 1, 1], decode=True, padding=4
            )
            torch.cuda.current_stream().synchronize()
            runtime.residency.poll()
            sessions.abort("a", "t")
            for name in ("a", "b", "c"):
                sessions.reset(name, close=True)
            if runtime.pool.free_slots != runtime.pool.capacity:
                raise RuntimeError("GPU slot leaked")
            if measurements is not None:
                measurements.append(
                    dict(
                        arm=arm,
                        page_interface="contract",
                        pool_bytes=runtime.pool.nbytes,
                        host_bytes=0
                        if runtime.host_pool is None
                        else runtime.host_pool.nbytes,
                        transfer_counters=runtime.metrics_snapshot()["counters"],
                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    )
                )
            runtime.close()
            runtime = sessions = None
            gc.collect()
    if not eager_only and not matrix_hbm_bytes:
        result.update(check_graph_replay(config, blocks, state_layout))
    return result


def check_graph_replay(config, blocks, backend_layout="paged"):
    """Replay after publish, slot reuse and page replacement in the same slot."""
    runtime = MemoryRuntime(
        PagedStatePool(
            {layer: config.state_shapes[layer] for layer in blocks},
            max_sessions_per_rank=3,
            max_inflight_commits_per_rank=1,
            device="cuda",
            backend_layout=backend_layout,
        )
    )
    sessions = runtime.worker_sessions
    logical = hasattr(sessions, "states")

    def physical(name):
        if logical:
            sessions.states.materialize(sessions.sessions[name])
            return sessions.states.resolve(sessions.sessions[name]).physical.slot_id
        return sessions.pool.sessions[name]

    for n, name in enumerate(("a", "b", "c")):
        sessions.create(name)
        for layer, shape in runtime.pool.geometry.layer_shapes.items():
            runtime.pool.write_layer(
                physical(name), layer, torch.full(shape, 0.01 * (n + 1))
            )
    sessions.set_memory_read("b", False)
    manager = MemoryDecodeGraph(
        SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
    )
    manager.allocate(6, "cuda")
    hidden = torch.ones(6, config.hidden_size, dtype=torch.bfloat16, device="cuda")
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            for layer, block in blocks.items():
                manager.read(layer, hidden, block)
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        for layer, block in blocks.items():
            manager.read(layer, hidden, block)
    result = {}
    for phase in range(4):
        torch.cuda.current_stream().synchronize()
        runtime.residency.poll()
        if phase == 1:
            sessions.begin("a", "swap")
            transaction = sessions.transactions["a"]
            sessions.states.materialize_destination(transaction.candidate)
            candidate = (
                sessions.states.resolve(transaction.candidate).physical.slot_id
                if logical
                else transaction.slot
            )
            for layer, shape in runtime.pool.geometry.layer_shapes.items():
                runtime.pool.write_layer(candidate, layer, torch.full(shape, 0.04))
            sessions.states.mark_commit_applied(transaction.candidate)
            sessions.publish("a", "swap")
            sessions.reset("c", close=True)
            sessions.create("c")
            for layer, shape in runtime.pool.geometry.layer_shapes.items():
                runtime.pool.write_layer(physical("c"), layer, torch.full(shape, 0.05))
        elif phase == 2:
            sessions.reset("a")
        elif phase == 3:
            # Logical slot/generation stay fixed while COW replaces its pages.
            # A graph upload keyed only by slot IDs would read stale memory.
            for layer, shape in runtime.pool.geometry.layer_shapes.items():
                runtime.pool.write_layer(physical("c"), layer, torch.full(shape, 0.07))
        rids = [
            f"memt|c|query|g{phase}",
            "retired",
            f"memt|a|query|g{phase}",
            f"memt|b|query|g{phase}",
        ]
        for rid in (rids[0], rids[2], rids[3]):
            sessions.prepare(rid)
        runtime.begin(SimpleNamespace(rids=rids, forward_mode=Mode(True)))
        manager.upload(runtime)
        graph.replay()
        # The eager oracle resolves the expected current ownership independently.
        expected_slots = torch.tensor(
            [physical("c"), -1, physical("a"), -1, -1, -1],
            device="cuda",
            dtype=torch.int64,
        )
        for layer, block in blocks.items():
            observed = manager.residuals[layer, 6].clone()
            expected_states = torch.cat(
                [
                    runtime.pool.read_layer(int(slot), layer)
                    if slot >= 0
                    else torch.zeros(config.state_shapes[layer], device="cuda")
                    for slot in expected_slots.tolist()
                ]
            )
            expected, _ = block.packed(
                hidden,
                expected_states,
                lengths=(1,) * 6,
                commit=False,
                write_states=expected_states,
            )
            expected = torch.where(expected_slots[:, None] >= 0, expected, 0)
            if not torch.equal(observed, expected):
                raise RuntimeError(f"Graph replay disagrees after phase {phase}")
            host = observed.cpu().contiguous()
            result[f"graph/phase={phase}/residual/{layer}"] = {
                "shape": list(host.shape),
                "dtype": str(host.dtype),
                "sha256": hashlib.sha256(
                    host.view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
        runtime._layers.update(blocks)
        runtime.finish(True)
        for name in ("a", "b", "c"):
            sessions.fence(name)
    if manager.replays != 4 or manager.uploads != 4:
        raise RuntimeError("Unexpected replay metadata upload count")
    torch.cuda.synchronize()
    runtime.residency.poll()
    for name in ("a", "b", "c"):
        sessions.reset(name, close=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument(
        "--state-layout", choices=("contiguous", "paged"), default="paged"
    )
    parser.add_argument("--eager-only", action="store_true")
    parser.add_argument("--resources", type=Path)
    for name in ("matrix-hbm-bytes", "matrix-host-bytes", "matrix-window-bytes"):
        parser.add_argument("--" + name, type=int, default=0)
    parser.add_argument("--matrix-buffers", type=int, default=1)
    args = parser.parse_args()
    measurements = []
    with torch.inference_mode():
        result = run(
            args.checkpoint,
            state_layout=args.state_layout,
            eager_only=args.eager_only,
            measurements=measurements,
            matrix_hbm_bytes=args.matrix_hbm_bytes,
            matrix_host_bytes=args.matrix_host_bytes,
            matrix_window_bytes=args.matrix_window_bytes,
            matrix_buffers=args.matrix_buffers,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.resources:
        args.resources.parent.mkdir(parents=True, exist_ok=True)
        args.resources.write_text(json.dumps(measurements, indent=2) + "\n")
    if args.compare and result != json.loads(args.compare.read_text()):
        raise RuntimeError("GPU batch regression: residual or state tensors differ")
    print(f"Passed: {len(result)} GPU tensor checks across six feature configurations")


if __name__ == "__main__":
    main()
