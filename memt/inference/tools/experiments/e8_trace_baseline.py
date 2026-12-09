"""E8: real-trace replay against MemT memory and a Vanilla SGLang HiCache baseline.

The trace supplies round structure and token counts; prompts are deterministic
token ids of the same lengths. MemT is measured with per-turn eviction so each
round exercises a restore. The baseline sends the full history to a vanilla
SGLang server with hierarchical KV cache enabled, which is the KV-centric
serving path for the same-size base model.

``--execution recommended`` (default) runs MemT with its documented CUDA-graph
configuration. Vanilla SGLang already runs with graphs and overlap on, so
comparing against MemT's conservative eager defaults mostly measures serving
configuration, not the memory mechanism. ``--execution legacy`` reproduces
that eager configuration for the appendix.
"""

import argparse
import statistics
from pathlib import Path

from .common import (
    Client,
    Server,
    acquire_with_retry,
    create_with_retry,
    print_table,
    write_result,
)
from .workloads import load_trace

MEMT_ARMS = ("memory+kv", "memory")
BASELINES_DIR = Path(__file__).resolve().parent / "baselines"
# The launcher's documented recommended execution: metadata cache, slot reads,
# both CUDA-graph phases, and the memory decode graph with its companions.
RECOMMENDED_EXECUTION = {
    "MEMT_EXPERIMENT_METADATA_CACHE": "1",
    "MEMT_EXPERIMENT_SLOT_READ": "1",
    "MEMT_EXPERIMENT_PREFILL_GRAPH": "1",
    "MEMT_EXPERIMENT_DECODE_GRAPH": "1",
    "MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH": "1",
}


def _summary(rows, arm):
    latencies = sorted(row["latency_ms"] for row in rows if row["arm"] == arm)
    if not latencies:
        return None
    return {
        "arm": arm,
        "rounds": len(latencies),
        "mean_ms": statistics.fmean(latencies),
        "p50_ms": statistics.median(latencies),
        "p95_ms": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
        "max_ms": latencies[-1],
        "cached_tokens": sum(
            row.get("cached_tokens") or 0 for row in rows if row["arm"] == arm
        ),
    }


def _phases(rows):
    """Per-phase latency, so query time and per-turn session cost stay distinct."""
    fields = (
        ("create_ms", "create"),
        ("acquire_ms", "acquire"),
        ("latency_ms", "generate"),
        ("release_ms", "release"),
        ("evict_ms", "evict"),
        ("turn_ms", "turn"),
    )
    summary = []
    arms = []
    for row in rows:
        if row["arm"] not in arms:
            arms.append(row["arm"])
    for arm in arms:
        for field, label in fields:
            values = [row[field] for row in rows if row["arm"] == arm and field in row]
            if values:
                summary.append(
                    {
                        "arm": arm,
                        "phase": label,
                        "p50_ms": statistics.median(values),
                        "mean_ms": statistics.fmean(values),
                    }
                )
    return summary


def run_memt(client, specs, *, retain_kv, max_new_tokens):
    import time

    arm = "memory+kv" if retain_kv else "memory"
    prefix = "memt-kv" if retain_kv else "memt-mem"
    rows = []
    for spec in specs:
        session = f"{prefix}-{spec['id']}"
        history = []
        created = False
        steps = [spec["prompt"]] + list(spec["steps"])
        for step_index, tokens in enumerate(steps):
            if retain_kv:
                history.extend(tokens)
                input_ids = history
            else:
                input_ids = tokens
            started = time.perf_counter()
            if not created:
                status, body = create_with_retry(client, session, retain_kv=retain_kv)
                if status != 200:
                    raise RuntimeError(f"create {session}: {status} {body}")
                created = True
            create_ms = (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            status, lease_body = acquire_with_retry(client, session)
            acquire_ms = (time.perf_counter() - started) * 1000.0
            if status != 200:
                raise RuntimeError(f"acquire {session}: {status} {lease_body}")
            lease = lease_body["lease"]

            started = time.perf_counter()
            status, body = client.generate(
                session, input_ids, lease=lease, max_new_tokens=max_new_tokens
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            client.release(session, lease)
            release_ms = (time.perf_counter() - started) * 1000.0
            if status != 200:
                raise RuntimeError(f"generate {session}: {status} {body}")
            meta = body.get("meta_info") or {}
            if retain_kv:
                history.extend(body.get("output_ids") or [])
            started = time.perf_counter()
            status, body = client.evict(session)
            evict_ms = (time.perf_counter() - started) * 1000.0
            if status != 200:
                raise RuntimeError(f"evict {session}: {status} {body}")
            created = False
            rows.append(
                {
                    "arm": arm,
                    "session": spec["source"],
                    "step": step_index,
                    "latency_ms": latency_ms,
                    "create_ms": create_ms,
                    "acquire_ms": acquire_ms,
                    "release_ms": release_ms,
                    "evict_ms": evict_ms,
                    "turn_ms": create_ms
                    + acquire_ms
                    + latency_ms
                    + release_ms
                    + evict_ms,
                    "cached_tokens": meta.get("cached_tokens"),
                }
            )
    return rows


def run_vanilla(client, specs, *, max_new_tokens, arm="vanilla-hicache"):
    rows = []
    import time

    for spec in specs:
        history = []
        for step_index, tokens in enumerate([spec["prompt"]] + list(spec["steps"])):
            history.extend(tokens)
            started = time.perf_counter()
            status, body = client.generate_native(
                history, max_new_tokens=max_new_tokens
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            if status != 200:
                raise RuntimeError(f"vanilla generate {spec['id']}: {status} {body}")
            meta = body.get("meta_info") or {}
            rows.append(
                {
                    "arm": arm,
                    "session": spec["source"],
                    "step": step_index,
                    "latency_ms": latency_ms,
                    "turn_ms": latency_ms,
                    "cached_tokens": meta.get("cached_tokens"),
                }
            )
            history.extend(body.get("output_ids") or [])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="MemT checkpoint")
    parser.add_argument("--base-model", required=True, help="same-size base checkpoint")
    parser.add_argument("--trace", required=True, help="TraceLab JSONL or .jsonl.gz")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=32768,
        help="drop trace sessions whose largest round exceeds this window",
    )
    parser.add_argument(
        "--max-prefill-tokens",
        type=int,
        default=32768,
        help="prefill window handed to both the MemT and the baseline servers",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=0.45,
        help="static pool fraction for both the MemT and the baseline servers",
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--baselines",
        default="hicache",
        help="comma-separated external baselines: hicache,lmcache,mooncake",
    )
    parser.add_argument(
        "--lmcache-config",
        default=None,
        help="LMCache YAML config; defaults to the bundled MP config",
    )
    parser.add_argument(
        "--mooncake-config",
        default=None,
        help="Mooncake store YAML config, required for the mooncake baseline",
    )
    parser.add_argument(
        "--execution",
        choices=("recommended", "legacy"),
        default="recommended",
        help="recommended CUDA graphs (default) or the legacy eager configuration",
    )
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    specs = load_trace(
        args.trace,
        limit=args.sessions,
        steps=args.steps,
        max_total_tokens=args.max_total_tokens,
    )
    if not specs:
        raise SystemExit("trace produced no eligible sessions")
    results = {
        "config": vars(args),
        "sessions": [
            {
                "id": spec["id"],
                "source": spec["source"],
                "prompt_tokens": len(spec["prompt"]),
                "append_tokens": [len(step) for step in spec["steps"]],
                "think_ms": spec["think_ms"],
            }
            for spec in specs
        ],
        "arms": [],
    }
    memt_env = {"MEMT_SNAPSHOT_RETENTION": "0"}
    if args.execution == "recommended":
        memt_env.update(RECOMMENDED_EXECUTION)
    base_extra = [
        "--max-prefill-tokens",
        str(args.max_prefill_tokens),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
    ]
    memt = Server(
        model=args.model,
        port=args.port,
        capacity=args.capacity,
        env=memt_env,
        extra_args=list(base_extra),
    )
    baseline_servers = []
    for name in [item.strip() for item in args.baselines.split(",") if item.strip()]:
        if name not in {"hicache", "lmcache", "mooncake"}:
            raise SystemExit(f"unknown baseline: {name}")
        extra = list(base_extra)
        env = {}
        hierarchical = True
        if name == "lmcache":
            config = args.lmcache_config or str(BASELINES_DIR / "lmcache_mp.yaml")
            extra += ["--enable-lmcache", "--lmcache-config-file", config]
            hierarchical = False
        elif name == "mooncake":
            if not args.mooncake_config:
                raise SystemExit(
                    "--mooncake-config is required for the mooncake baseline"
                )
            extra += ["--hicache-storage-backend", "mooncake"]
            env["SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"] = args.mooncake_config
        baseline_servers.append(
            (
                name,
                Server(
                    model=args.base_model,
                    state_dir=memt.state_dir.with_name(
                        memt.state_dir.name + f"-{name}"
                    ),
                    kind="sglang",
                    hierarchical_cache=hierarchical,
                    env=env,
                    extra_args=extra,
                ),
            )
        )
    common_rows = []
    try:
        memt.start()
        client = Client(memt.port)
        common_rows += run_memt(
            client, specs, retain_kv=True, max_new_tokens=args.max_new_tokens
        )
        common_rows += run_memt(
            client, specs, retain_kv=False, max_new_tokens=args.max_new_tokens
        )
        if not args.keep:
            # Release MemT before a baseline starts: the vanilla server sizes
            # its KV pool from the whole card, so two servers would not fit.
            memt.stop()
        for name, server in baseline_servers:
            server.start()
            try:
                client = Client(server.port)
                common_rows += run_vanilla(
                    client,
                    specs,
                    max_new_tokens=args.max_new_tokens,
                    arm=f"vanilla-{name}",
                )
            finally:
                if not args.keep:
                    server.stop()
    finally:
        if not args.keep:
            memt.stop()
            memt.cleanup()
            for _, server in baseline_servers:
                server.cleanup()

    versions = {}
    for module in ("sglang", "lmcache", "mooncake"):
        try:
            versions[module] = getattr(__import__(module), "__version__", None)
        except ImportError:
            versions[module] = None
    results["versions"] = versions
    results["rounds"] = common_rows
    arm_names = list(dict.fromkeys(row["arm"] for row in common_rows))
    results["arms"] = [
        summary
        for arm in arm_names
        if (summary := _summary(common_rows, arm)) is not None
    ]
    # A forced eviction every round means the turn cost is create + query +
    # evict, not the query alone. Reporting both keeps that distinction honest.
    results["phases"] = _phases(common_rows)
    path = write_result("e8-trace-baseline", results)
    print_table(
        results["arms"],
        ["arm", "rounds", "mean_ms", "p50_ms", "p95_ms", "max_ms", "cached_tokens"],
    )
    print_table(
        results["phases"],
        ["arm", "phase", "p50_ms", "mean_ms"],
    )
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
