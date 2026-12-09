"""P1: capacity pressure at long context under interleaved sessions.

Every run replays more concurrent agent sessions than the rank can hold, with a
think gap between turns so they interleave. It sweeps context length and session
count and reports throughput, tail latency, restore outcomes and evictions for
memory-only, memory+KV, an adaptive arm that keeps KV only when the online cost
model says it pays, and a stateless native (HiCache-style) baseline.

Latency is split three ways, because mixing them made earlier numbers
unreadable: the *cold* first turn always pays a full prefill, while steady-state
turns are *resident* (no restore this turn) or *spilled* (the create came back
from a snapshot). Reporting one percentile across all three lets a handful of
cold prefills land in the resident bucket and masquerade as KV overhead.
"""

import argparse
import random
import zlib
from pathlib import Path

from .common import (
    DEFAULT_MODEL,
    MODEL_ROOT,
    Client,
    Server,
    print_table,
    summarize,
    warmup,
    write_result,
)
from .replay import run_native_replay, run_replay
from .workloads import synthetic_sessions

# The launcher's documented recommended execution. Kept local so this file can
# run while the E1-E7 matrix is importing the shared modules.
RECOMMENDED_EXECUTION = {
    "MEMT_EXPERIMENT_METADATA_CACHE": "1",
    "MEMT_EXPERIMENT_SLOT_READ": "1",
    "MEMT_EXPERIMENT_PREFILL_GRAPH": "1",
    "MEMT_EXPERIMENT_DECODE_GRAPH": "1",
    "MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH": "1",
}

# CLI name -> (label, retain_kv, kv_adaptive, stateless, backend). "hicache"
# is the fair external baseline: the same turn shape against vanilla SGLang with
# hierarchical KV cache instead of MemT snapshots.
ARMS = {
    "memory": ("memory", False, False, False, "memt"),
    "kv": ("memory+kv", True, False, False, "memt"),
    "adaptive": ("adaptive", True, True, False, "memt"),
    "native": ("native", False, False, True, "memt"),
    "hicache": ("hicache", False, False, True, "sglang"),
}

DEFAULT_BASE_MODEL = str(Path(MODEL_ROOT) / "Qwen2.5-0.5B-Instruct")


def load_specs(count, steps, base, append, think_ms, prefix, seed=7):
    specs = synthetic_sessions(
        count,
        steps=steps,
        base_tokens=base,
        append_tokens=append,
        think_ms=think_ms,
        seed=seed,
    )
    return [{**spec, "id": f"{prefix}-{spec['id']}"} for spec in specs]


def _latencies(records, *, step=None, restored=None, slo_ms=None):
    values = []
    for record in records:
        if record["status"] != 200:
            continue
        if step is not None and (record.get("step") or 0) != step:
            continue
        if restored is not None and bool(record.get("restored")) != restored:
            continue
        values.append(record["latency_ms"])
    if slo_ms is None:
        return values
    return sum(1 for value in values if value <= slo_ms)


def run_arm(port, specs, *, retain_kv, kv_adaptive, stateless, commit_memory,
            slo_ms, label):
    client = Client(port)
    client.metrics(reset=True)
    if stateless:
        records, elapsed = run_native_replay(port, specs)
    else:
        records, elapsed = run_replay(
            port,
            specs,
            retain_kv=retain_kv,
            kv_adaptive=kv_adaptive,
            commit_memory=commit_memory,
        )
    metrics = client.metrics_aggregate()
    counters = metrics.get("counters", {})
    gauges = metrics.get("gauges", {})
    ok = [record for record in records if record["status"] == 200]
    steady = [record for record in ok if (record.get("step") or 0) > 0]
    cold = [record for record in ok if (record.get("step") or 0) == 0]
    resident = _latencies(steady, restored=False)
    spilled = _latencies(steady, restored=True)
    # A first-turn checkpoint queues its own prefill/commit ahead of later
    # turns, so a committed run only reaches its steady state after that wave.
    # Report it separately instead of letting the checkpoint shadow the tail.
    settled = [
        record
        for record in ok
        if (record.get("step") or 0) >= (3 if commit_memory else 1)
    ]
    sent = [record["sent_tokens"] for record in records
            if isinstance(record.get("sent_tokens"), int)]
    return {
        "arm": label,
        **summarize([record["latency_ms"] for record in ok]),
        **summarize([record["latency_ms"] for record in steady], prefix="steady_latency"),
        **summarize([record["latency_ms"] for record in cold], prefix="cold_latency"),
        **summarize([record["latency_ms"] for record in settled], prefix="settled_latency"),
        **summarize(resident, prefix="resident_latency"),
        **summarize(spilled, prefix="spilled_latency"),
        "requests": len(records),
        "ok": len(ok),
        "steady_ok": len(steady),
        "success_rate": len(ok) / len(records) if records else 0.0,
        "turns_per_s": len(ok) / elapsed if elapsed else 0.0,
        "steady_turns_per_s": len(steady) / elapsed if elapsed else 0.0,
        "goodput": _latencies(records, slo_ms=slo_ms) / elapsed if elapsed else 0.0,
        "steady_goodput": _latencies(steady, slo_ms=slo_ms) / elapsed if elapsed else 0.0,
        "settled_goodput": (
            _latencies(settled, slo_ms=slo_ms) / elapsed if elapsed else 0.0
        ),
        "sent_tokens_mean": (sum(sent) / len(sent)) if sent else None,
        "sent_tokens_max": max(sent) if sent else None,
        "delta_requests": sum(1 for record in records if record.get("delta")),
        "restored": sum(1 for record in records if record.get("restored")),
        "restored_kv": sum(1 for record in records if record.get("restored_kv")),
        "degraded": int(counters.get("kv.degraded", 0) or 0),
        "policy_skips": int(counters.get("kv.retain_skip_cost", 0) or 0),
        "retain_skips": int(counters.get("kv.retain_skip", 0) or 0),
        "create_evictions": int(counters.get("evict.idle", 0) or 0),
        "policy_margin": gauges.get("kv.policy_margin_ms_per_token"),
        "policy_reuse": gauges.get("kv.policy_reuse_probability"),
    }, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="vanilla SGLang checkpoint for the hicache baseline (same tokenizer)",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=0,
        help="sessions per rank; 0 auto-sizes from the KV budget",
    )
    parser.add_argument(
        "--commits",
        type=int,
        default=2,
        help="max concurrent commit transactions; long contexts need a small bound",
    )
    parser.add_argument("--contexts", default="8192,16384,24576")
    parser.add_argument("--loads", default="8,16")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--append", type=int, default=256)
    parser.add_argument("--think-ms", type=int, default=50)
    parser.add_argument("--slo-ms", type=float, default=500.0)
    parser.add_argument(
        "--arms",
        default="memory,kv,adaptive,native",
        help="comma-separated subset of memory,kv,adaptive,native,hicache",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="run each (context, load, arm) this many times with a fresh server state",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--commit",
        action="store_true",
        help="checkpoint each session once (first turn) and reuse memory after",
    )
    parser.add_argument(
        "--commit-every",
        action="store_true",
        help="checkpoint every turn (stresses the commit protocol, not the reuse path)",
    )
    parser.add_argument(
        "--kv-retain-max-tokens",
        type=int,
        default=0,
        help="adaptive arm: hard cap on a captured KV prefix; 0 uses the cost model alone",
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=0.45,
        help="static memory fraction; long prefills need more KV/activation headroom",
    )
    parser.add_argument(
        "--execution",
        choices=("recommended", "legacy"),
        default="recommended",
        help="recommended CUDA graphs (default) or the legacy eager configuration",
    )
    parser.add_argument(
        "--interleave",
        action="store_true",
        help=(
            "restart the server per group per repeat and shuffle group order, "
            "so both arms see the same host-load window"
        ),
    )
    parser.add_argument(
        "--decode-steps",
        type=int,
        default=0,
        help=(
            "pass --num-continuous-decode-steps to MemT servers; 0 keeps the "
            "server default"
        ),
    )
    parser.add_argument(
        "--conservativeness",
        type=float,
        default=None,
        help=(
            "pass --schedule-conservativeness to every server; unset keeps the "
            "SGLang default"
        ),
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    contexts = [int(value) for value in args.contexts.split(",")]
    loads = [int(value) for value in args.loads.split(",")]
    arms = [value.strip() for value in args.arms.split(",") if value.strip()]
    unknown = [value for value in arms if value not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {', '.join(unknown)}")
    if args.decode_steps < 0:
        raise SystemExit("--decode-steps must be non-negative")
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    if max(contexts) + args.append * (args.steps - 1) + 16 > 32768:
        raise SystemExit("context + appends exceed the 32768 token window")
    rng = random.Random(args.seed)

    # The fixed baseline arm must always capture KV; the adaptive arm uses the
    # online cost model. They cannot share a policy, so they get separate
    # servers, and arm order inside each server is shuffled per repeat to stop
    # the first arm from inheriting a cold cache advantage.
    groups = []
    baseline = [
        value
        for value in arms
        if value != "adaptive" and ARMS[value][4] == "memt"
    ]
    if baseline:
        groups.append(
            {"policy": "fixed", "threshold": 0, "arms": baseline, "kind": "memt"}
        )
    if "adaptive" in arms:
        groups.append(
            {
                "policy": "cost",
                "threshold": args.kv_retain_max_tokens,
                "arms": ["adaptive"],
                "kind": "memt",
            }
        )
    if "hicache" in arms:
        groups.append(
            {"policy": "fixed", "threshold": 0, "arms": ["hicache"], "kind": "sglang"}
        )

    results = {
        "config": vars(args),
        "policy": "steady-state turns exclude the cold first prefill",
        "rows": [],
    }
    table = []
    def server_for(group):
        vanilla = group["kind"] == "sglang"
        env = (
            {}
            if vanilla
            else {
                "MEMT_SNAPSHOT_RETENTION": "0",
                # A hard cap still bounds a capture when the model says yes; 0
                # means no cap, so the online decision is the only gate.
                "MEMT_KV_RETAIN_MAX_TOKENS": str(group["threshold"]),
                "MEMT_KV_POLICY": group["policy"],
            }
        )
        if args.execution == "recommended" and not vanilla:
            env.update(RECOMMENDED_EXECUTION)
        extra_args = [
            "--random-seed",
            "42",
            "--max-prefill-tokens",
            "32768",
            "--mem-fraction-static",
            str(args.mem_fraction_static),
        ]
        if args.decode_steps and not vanilla:
            extra_args += ["--num-continuous-decode-steps", str(args.decode_steps)]
        if args.conservativeness is not None:
            extra_args += [
                "--schedule-conservativeness",
                str(args.conservativeness),
            ]
        return Server(
            model=args.base_model if vanilla else args.model,
            port=args.port if len(groups) == 1 else None,
            state_dir=args.state_dir,
            capacity=args.capacity,
            commits=args.commits,
            kind=group["kind"],
            env=env,
            # The launcher defaults to 16384, which is below the long contexts
            # this sweep offers. Raise it to the model window so the first
            # prompt fits.
            extra_args=extra_args,
        )

    def run_pass(server, group, repeat):
        order = list(group["arms"])
        rng.shuffle(order)
        for context in contexts:
            for load in loads:
                for arm in order:
                    label, retain_kv, kv_adaptive, stateless, _ = ARMS[arm]
                    prefix = f"p1-{repeat}-{context}-{load}-{arm}"
                    specs = load_specs(
                        load,
                        args.steps,
                        context,
                        args.append,
                        args.think_ms,
                        prefix,
                        # Identical token content across repeats would
                        # warm the radix cache for the next repeat and
                        # turn a repeat into a best case (HiCache showed
                        # 60+ turns/s on rep 1 with the same prompts).
                        seed=args.seed
                        + 10000 * repeat
                        + 100 * (context // 1024)
                        + zlib.crc32(arm.encode()) % 97,
                    )
                    summary, records = run_arm(
                        server.port,
                        specs,
                        retain_kv=retain_kv,
                        kv_adaptive=kv_adaptive,
                        stateless=stateless,
                        commit_memory=(
                            "every"
                            if args.commit_every
                            else ("first" if args.commit else None)
                        ),
                        slo_ms=args.slo_ms,
                        label=label,
                    )
                    row = {
                        "repeat": repeat,
                        "context": context,
                        "load": load,
                        "capacity": args.capacity,
                        "threshold": group["threshold"],
                        "policy": group["policy"],
                        "commit": (
                            "every"
                            if args.commit_every
                            else ("first" if args.commit else None)
                        ),
                        **summary,
                    }
                    results["rows"].append(row)
                    results["rows"][-1]["records"] = records
                    table.append(
                        {
                            "arm": row["arm"],
                            "rep": repeat,
                            "ctx": context,
                            "load": load,
                            "cap": args.capacity,
                            "thr": group["threshold"],
                            "steady p50": round(
                                row.get("steady_latency_p50_ms", 0), 1
                            ),
                            "steady p95": round(
                                row.get("steady_latency_p95_ms", 0), 1
                            ),
                            "cold p50": round(
                                row.get("cold_latency_p50_ms", 0), 1
                            ),
                            "settled p50": round(
                                row.get("settled_latency_p50_ms", 0), 1
                            ),
                            "settled p95": round(
                                row.get("settled_latency_p95_ms", 0), 1
                            ),
                            "ok": f"{row['ok']}/{row['requests']}",
                            "res/spill": (
                                f"{row['resident_latency_count']}/"
                                f"{row['spilled_latency_count']}"
                            ),
                            "spill p50": round(
                                row.get("spilled_latency_p50_ms", 0), 1
                            ),
                            "kv": row["restored_kv"],
                            "deg": row["degraded"],
                            "policy skip": row["policy_skips"],
                            "sent": (
                                round(row["sent_tokens_mean"])
                                if row["sent_tokens_mean"] is not None
                                else ""
                            ),
                            "turns/s": round(row["turns_per_s"], 2),
                            "steady/s": round(
                                row["steady_turns_per_s"], 2
                            ),
                            "gput/s": round(row["goodput"], 2),
                            "steady gput": round(
                                row["steady_goodput"], 2
                            ),
                        }
                    )
                    print(
                        f"[p1] {group['policy']} rep={repeat} "
                        f"ctx={context} load={load} {row['arm']}: "
                        f"steady_p50={table[-1]['steady p50']} "
                        f"steady_p95={table[-1]['steady p95']} "
                        f"turns/s={table[-1]['turns/s']} "
                        f"sent={table[-1]['sent']}",
                        flush=True,
                    )

    if args.interleave:
        # Interleave groups in time: every repeat restarts its server and the
        # group order is shuffled, so neither arm only sees an idle host window.
        schedule = []
        for repeat in range(args.repeats):
            order = list(groups)
            rng.shuffle(order)
            schedule.extend((group, repeat) for group in order)
    else:
        schedule = [
            (group, repeat) for group in groups for repeat in range(args.repeats)
        ]
    for group, repeat in schedule:
        server = server_for(group)
        try:
            server.start()
            warmup(server.port)
            run_pass(server, group, repeat)
        finally:
            server.stop()
            if not args.keep:
                server.cleanup()

    print_table(
        table,
        [
            "arm",
            "rep",
            "ctx",
            "load",
            "cap",
            "thr",
            "steady p50",
            "steady p95",
            "cold p50",
            "settled p50",
            "settled p95",
            "ok",
            "res/spill",
            "spill p50",
            "kv",
            "deg",
            "policy skip",
            "sent",
            "turns/s",
            "steady/s",
            "gput/s",
            "steady gput",
        ],
    )
    path = write_result("p1-pressure", results)
    print(f"result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
