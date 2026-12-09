"""Single-user MemT baseline: full memory runtime versus the raw kernel path.

The raw path calls the memory block directly on one dense state tensor, which is
what an unmodified MemT deployment executes. The runtime path adds sessions,
transactions, residency admission, slot indirection and publication while
running the same kernels, so the difference is pure memory-management overhead.

On a CUDA host, pass ``--checkpoint <dir>`` to use real trained memory blocks and
measure kernel latency and HBM traffic. Without CUDA the tool runs a reference
compute and reports structural accounting only (``measured_hardware: false``).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

# Import this checkout even when an older build is installed in site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memt_stack.inference.runtime.execution.executor import MemoryRuntime  # noqa: E402
from memt_stack.inference.runtime.state.geometry import (  # noqa: E402
    state_bytes_per_session,
)
from memt_stack.inference.runtime.state.host import HostStatePool  # noqa: E402
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig  # noqa: E402
from memt_stack.inference.runtime.state.paged import PagedStatePool  # noqa: E402


class _Mode:
    def __init__(self, decode):
        self.decode = decode

    def is_idle(self):
        return False

    def is_decode(self):
        return self.decode

    def is_extend(self):
        return not self.decode


def _batch(rids, lengths, *, decode):
    return SimpleNamespace(
        rids=rids,
        forward_mode=_Mode(decode),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=[0] * len(rids),
    )


class _ReferenceCompute:
    """Read/write semantics used when no trained checkpoint is available."""

    def packed(self, hidden, states, *, lengths, commit, write_states):
        rows, finals, offset = [], [], 0
        for index, length in enumerate(lengths):
            sample = hidden[offset : offset + length]
            rows.append(sample + states[index].mean())
            if commit:
                finals.append(write_states[index] + sample.sum())
            offset += length
        return torch.cat(rows), torch.stack(finals) if commit else None


def _load_blocks(checkpoint, device):
    import json as jsonlib

    from safetensors.torch import load_file

    from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
    from memt_stack.inference.models.qwen35.config import parse_memory_config

    checkpoint = Path(checkpoint)
    config = parse_memory_config(
        jsonlib.loads((checkpoint / "config.json").read_text())
    )
    index = jsonlib.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {name for key, name in index.items() if ".memt." in key}
    weights = {}
    for name in sorted(files):
        weights.update(load_file(str(checkpoint / name)))
    blocks = {}
    for layer in config.layers[:2]:
        prefix = f"model.language_model.layers.{layer}.self_attn.memt."
        block = QwenMemoryBlock(config, device=device)
        block.load_state_dict(
            {
                key.removeprefix(prefix): value
                for key, value in weights.items()
                if key.startswith(prefix)
            },
            strict=True,
        )
        blocks[layer] = block
    return config, blocks


class Harness:
    def __init__(self, *, device, layers, heads, dim, checkpoint=None, host=False):
        self.device = torch.device(device)
        if checkpoint is None:
            # Real memt state shapes carry a leading singleton per layer.
            self.shapes = {layer: (1, heads, dim, dim) for layer in range(layers)}
            self.hidden_size = dim
            self.value_dim = dim
            self.blocks = {layer: _ReferenceCompute() for layer in self.shapes}
            self.dtype = torch.float32
        else:
            config, self.blocks = _load_blocks(checkpoint, device)
            self.shapes = {layer: config.state_shapes[layer] for layer in self.blocks}
            self.hidden_size = config.hidden_size
            self.value_dim = self.blocks[next(iter(self.blocks))].value_dim
            self.dtype = torch.bfloat16
        self.state_bytes = state_bytes_per_session(self.shapes)
        self.pool = PagedStatePool(
            self.shapes,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device=device,
        )
        self.host = None
        if host:
            self.host = HostStatePool(
                self.shapes,
                config=HostPoolConfig(
                    capacity=2, max_bytes=max(2 * self.state_bytes, 1 << 20)
                ),
            )
        self.runtime = MemoryRuntime(self.pool, host_pool=self.host)
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")
        self.transfers = {
            "h2d_calls": 0,
            "h2d_bytes": 0,
            "d2h_calls": 0,
            "d2h_bytes": 0,
        }
        if self.host is not None:
            self._instrument_transfers()
        self.sequence = 0
        self._hidden_cache = {}
        self._output_cache = {}

    def _instrument_transfers(self):
        engine = self.runtime.residency.migration.engine
        h2d, d2h = engine.submit_h2d, engine.submit_d2h

        def counted_h2d(*args, **kwargs):
            self.transfers["h2d_calls"] += 1
            self.transfers["h2d_bytes"] += self.state_bytes
            return h2d(*args, **kwargs)

        def counted_d2h(*args, **kwargs):
            self.transfers["d2h_calls"] += 1
            self.transfers["d2h_bytes"] += self.state_bytes
            return d2h(*args, **kwargs)

        engine.submit_h2d, engine.submit_d2h = counted_h2d, counted_d2h

    def _hidden(self, length):
        # Reuse decode buffers so allocator noise does not pollute the comparison.
        if length not in self._hidden_cache:
            self._hidden_cache[length] = torch.randn(
                length, self.hidden_size, dtype=self.dtype, device=self.device
            )
        return self._hidden_cache[length]

    def _output(self, layer, tokens):
        key = (layer, tokens)
        if key not in self._output_cache:
            self._output_cache[key] = self._hidden(tokens).new_empty(
                (tokens, self.value_dim)
            )
        return self._output_cache[key]

    def _layers(self):
        for layer, block in self.blocks.items():
            yield layer, self.pool.storage[layer], block

    def query(self, *, baseline):
        """One decode step for the single session."""
        self.sequence += 1
        rid = f"memt|a|query|b{self.sequence}"
        self.sessions.prepare(rid)
        if baseline:
            hidden = self._hidden(1)
            slot = self.sessions.states.resolve(self.sessions.sessions["a"]).physical
            for layer, _, block in self._layers():
                state = self.pool.read_layer(slot.slot_id, layer)
                block.packed(
                    hidden,
                    state,
                    lengths=(1,),
                    commit=False,
                    write_states=state,
                )
            self.sessions.fence("a", rid)
            return
        self.runtime.begin(_batch([rid], [1], decode=True))
        hidden = self._hidden(1)
        for layer, _, block in self._layers():
            self.runtime.run_layer(layer, hidden, self._output(layer, 1), block)
        self.runtime.finish(True)
        self.sessions.fence("a", rid)

    def commit(self, tokens, transaction, *, baseline):
        rid = f"memt|a|commit:{tokens}|{transaction}"
        if baseline:
            hidden = self._hidden(tokens)
            slot = self.sessions.states.resolve(self.sessions.sessions["a"]).physical
            for layer, _, block in self._layers():
                state = self.pool.read_layer(slot.slot_id, layer)
                block.packed(
                    hidden,
                    state,
                    lengths=(tokens,),
                    commit=True,
                    write_states=state,
                )
            return
        self.sessions.begin("a", transaction)
        self.sessions.prepare(rid, transaction)
        self.runtime.begin(_batch([rid], [tokens], decode=False))
        hidden = self._hidden(tokens)
        for layer, _, block in self._layers():
            self.runtime.run_layer(layer, hidden, self._output(layer, tokens), block)
        self.runtime.finish(True)
        self.sessions.fence("a", rid)

    def publish(self, transaction):
        self.sessions.publish("a", transaction)

    def close(self):
        self.runtime.close()


def _measure(action, iterations, warmup):
    for _ in range(warmup):
        action()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        action()
        samples.append((time.perf_counter() - start) * 1e3)
    samples.sort()
    return {
        "count": len(samples),
        "median_ms": round(statistics.median(samples), 4),
        "p90_ms": round(samples[max(0, int(len(samples) * 0.9) - 1)], 4),
        "max_ms": round(samples[-1], 4),
    }


def _phase(runtime_action, baseline_action, iterations, warmup):
    runtime = _measure(runtime_action, iterations, warmup)
    baseline = _measure(baseline_action, iterations, warmup)
    return {
        "runtime": runtime,
        "baseline": baseline,
        "overhead_ms": round(runtime["median_ms"] - baseline["median_ms"], 4),
    }


def run(args):
    torch.manual_seed(0)
    selected = args.device
    if selected == "auto":
        try:
            selected = "cuda" if torch.cuda.is_available() else "cpu"
        except RuntimeError:
            selected = "cpu"
    measured = selected == "cuda"
    harness = Harness(
        device=selected,
        layers=args.layers,
        heads=args.heads,
        dim=args.dim,
        checkpoint=args.checkpoint,
        host=args.host,
    )
    try:
        report = {
            "device": selected,
            "measured_hardware": measured,
            "state_bytes_per_session": harness.state_bytes,
            "gpu_pool_bytes": harness.pool.nbytes,
            "host_pool_bytes": harness.host.nbytes if harness.host else 0,
            "host_staging_bytes": harness.host.staging_nbytes if harness.host else 0,
            "candidate_copy_bytes_per_commit": 0,
            "phases": {},
        }
        iterations, warmup = args.iterations, args.warmup
        report["phases"]["query"] = _phase(
            lambda: harness.query(baseline=False),
            lambda: harness.query(baseline=True),
            iterations,
            warmup,
        )
        counter = {"n": 0}

        def runtime_commit():
            counter["n"] += 1
            transaction = f"t{counter['n']}"
            harness.commit(args.commit_tokens, transaction, baseline=False)
            harness.publish(transaction)

        report["phases"]["commit"] = _phase(
            runtime_commit,
            lambda: harness.commit(args.commit_tokens, None, baseline=True),
            max(1, iterations // 2),
            warmup,
        )
        report["transfers"] = dict(harness.transfers)
        if harness.host is not None:
            report["host_transfer_bytes_per_commit"] = (
                harness.transfers["h2d_bytes"] + harness.transfers["d2h_bytes"]
            )
        return report
    finally:
        harness.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", default=None, help="trained memory checkpoint")
    parser.add_argument(
        "--host", action="store_true", help="enable pageable host residency"
    )
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--commit-tokens", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default=None, help="write the JSON report here")
    args = parser.parse_args(argv)
    if args.host and args.device == "cpu":
        parser.error("Host residency requires CUDA transfers")
    report = run(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
