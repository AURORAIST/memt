"""Scripted four-session mixed requests: correctness, wall time, then profiling.

These traces are representative scripts, not recorded production arrivals.
All snapshots and profiling are outside the ordinary timing measurements.
"""

import argparse
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from resident_profile import (
    digest,
    gpu_snapshot,
    profile_command,
    server_configuration,
    sources,
    write,
)

from memt_stack.inference.client import NativeClient, load_chat_format
from tools.mixed_workload import (
    MIXES,
    host_call_delta,
    memory_delta,
    replay_delta,
    schedule,
    user_streams,
    waves,
)
from tools.resident_profile import read_trace


def audit(client):
    return client._http("/memt/resident_profile", None)


def run(args, client, directory):
    from transformers import AutoTokenizer

    formatting, _ = load_chat_format(
        args.checkpoint,
        tokenizer=AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True),
        chat_template_kwargs={"enable_thinking": False},
    )
    documents = {
        i: formatting.document(
            f"User {i}. The garden has red flowers and green trees. " * 80
        )[:512]
        for i in range(4)
    }
    prompts = {
        i: formatting.prompt(
            [
                dict(
                    role="user",
                    content=f"User {i}. Count from one to thirty, separated by spaces.",
                )
            ]
        )
        for i in range(4)
    }
    cells = []

    @contextmanager
    def initialized(label):
        sessions = []
        try:
            with ExitStack() as stack:
                leases = []
                for i in range(4):
                    sessions.append(client.create_session(f"mixed-{label}-u{i}"))
                    leases.append(stack.enter_context(client.lease(sessions[-1])))
                    client.commit(sessions[-1], documents[i], lease=leases[-1])
                    client.query(
                        sessions[-1],
                        prompts[i],
                        lease=leases[-1],
                        max_new_tokens=32,
                        sampling={"temperature": 0},
                    )
                yield sessions, leases
        finally:
            for session in reversed(sessions):
                client.close(session)

    def request(event, sessions, leases):
        user = event["session"]
        if event["operation"] == "commit":
            client.commit(sessions[user], documents[user], lease=leases[user])
            return None
        return client.query(
            sessions[user],
            prompts[user],
            lease=leases[user],
            max_new_tokens=32,
            sampling={"temperature": 0},
        )["output_ids"]

    def execute(events, sessions, leases):
        commits = threading.BoundedSemaphore(2)

        def one(event):
            start = time.perf_counter()
            if event["operation"] == "commit":
                with commits:
                    output = request(event, sessions, leases)
            else:
                output = request(event, sessions, leases)
            return dict(
                event, http_ms=(time.perf_counter() - start) * 1000, output_ids=output
            )

        rows = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            if args.concurrency == 1 or args.execution_strategy == "waves":
                for wave in waves(events, args.concurrency):
                    rows.extend(executor.map(one, wave))
            else:

                def user(events):
                    return [one(event) for event in events]

                for stream_rows in executor.map(user, user_streams(events)):
                    rows.extend(stream_rows)
        return sorted(rows, key=lambda row: row["sequence"])

    for label in args.workloads:
        writes, reads = MIXES[label]
        events, correctness, timing = schedule(label), [], []
        with initialized(label + "-correctness") as (sessions, leases):
            known = {
                i: digest(
                    client,
                    sessions[i],
                    leases[i],
                    directory,
                    f"{label}-u{i}-initial.safetensors",
                )
                for i in range(4)
            }
            last_audit = audit(client)
            counters = last_audit["actual_graph_replays"]
            for event in events:
                user, before = event["session"], known[event["session"]]
                output = request(event, sessions, leases)
                after = digest(
                    client,
                    sessions[user],
                    leases[user],
                    directory,
                    f"{label}-u{user}-event{event['sequence']}.safetensors",
                )
                allocation = audit(client)
                delta = replay_delta(counters, allocation["actual_graph_replays"])
                if event["operation"] == "query" and before != after:
                    raise RuntimeError("Read-only query changed state")
                if event["operation"] == "commit" and any(delta.values()):
                    raise RuntimeError("Write unexpectedly replayed a graph")
                correctness.append(
                    dict(
                        event,
                        output_ids=output,
                        published_before=before,
                        published_after=after,
                        graph_delta=delta,
                        memory_progress=memory_delta(last_audit, allocation),
                        host_call_wall_delta=host_call_delta(last_audit, allocation),
                    )
                )
                known[user], counters = after, allocation["actual_graph_replays"]
                last_audit = allocation

        for repeat in range(args.repeats):
            with initialized(f"{label}-timing{repeat}") as (sessions, leases):
                before = audit(client)
                started = time.perf_counter()
                rows = execute(events, sessions, leases)
                wall = time.perf_counter() - started
                after = audit(client)
                final_states = {
                    i: digest(
                        client,
                        sessions[i],
                        leases[i],
                        directory,
                        f"{label}-timing{repeat}-u{i}-final.safetensors",
                    )
                    for i in range(4)
                }
                timing.append(
                    dict(
                        wall_seconds=wall,
                        requests_per_second=len(events) / wall,
                        output_tokens=sum(len(row["output_ids"] or []) for row in rows),
                        rows=rows,
                        published_after=final_states,
                        native_batch_steps={
                            key: value - before["native_batch_steps"].get(key, 0)
                            for key, value in after["native_batch_steps"].items()
                        },
                        memory_progress=memory_delta(before, after),
                        host_call_wall_delta=host_call_delta(before, after),
                        graph_delta=replay_delta(
                            before["actual_graph_replays"],
                            after["actual_graph_replays"],
                        ),
                    )
                )

        with initialized(label + "-profile") as (sessions, leases):
            before = audit(client)
            trace_dir = args.output / label
            profile_command(
                client,
                "/start_profile",
                dict(
                    output_dir=str(trace_dir),
                    activities=["CPU", "GPU"],
                    with_stack=False,
                    record_shapes=False,
                    profile_id=label,
                ),
            )
            try:
                profile_rows = execute(events[: writes + reads], sessions, leases)
            finally:
                profile_command(client, "/stop_profile", {})
            after = audit(client)
            files = list(trace_dir.rglob("*.trace.json*"))
            if len(files) != 1:
                raise RuntimeError("Expected one single-rank trace")
            trace = read_trace(files[0])
            launches = sum(
                call["operations"]
                for scope in trace["cpu_cuda_calls_by_scope"].values()
                for name, call in scope.items()
                if "GraphLaunch" in name
            )
            profile = dict(
                trace=trace,
                trace_file=str(files[0]),
                cuda_graph_launches=launches,
                memory_progress=memory_delta(before, after),
                host_call_wall_delta=host_call_delta(before, after),
                output_ids=[row["output_ids"] for row in profile_rows],
                graph_delta=replay_delta(
                    before["actual_graph_replays"], after["actual_graph_replays"]
                ),
                writes=writes,
                queries=reads,
                allocation=after,
            )
            if after["host_backed"] or after["external_storage"]:
                raise RuntimeError("The mixed workload requires fully resident state")
        cells.append(
            dict(label=label, correctness=correctness, timing=timing, profile=profile)
        )
        write(args.output / "cells.json", cells)
    return dict(
        completed=True,
        cells=cells,
        native_mode=args.native_mode,
        concurrency=args.concurrency,
        execution_strategy=args.execution_strategy,
        workloads=args.workloads,
        inputs=dict(
            document_tokens={k: len(v) for k, v in documents.items()},
            prompt_tokens={k: len(v) for k, v in prompts.items()},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument(
        "--native-mode",
        choices=["eager", "decode_graph", "graphs", "memory_graph"],
        required=True,
    )
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--workloads", nargs="+", choices=list(MIXES), default=list(MIXES)
    )
    parser.add_argument("--concurrency", type=int, choices=[1, 4], default=1)
    parser.add_argument(
        "--execution-strategy", choices=["waves", "independent"], default="independent"
    )
    parser.add_argument("--port", type=int, default=30213)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Positive repetitions required")
    if len(args.workloads) != len(set(args.workloads)):
        parser.error("Duplicate workloads")
    args.checkpoint, args.output = args.checkpoint.resolve(), args.output.resolve()
    args.output.mkdir(exist_ok=False, parents=True)
    root = (args.source_root or Path(__file__).resolve().parents[3]).resolve()
    first = gpu_snapshot()
    write(args.output / "preflight.json", first)
    if first["processes"] and not args.allow_shared_gpu:
        raise SystemExit("Shared GPU: explicit exploratory opt-in required")
    before = sources(root, args.checkpoint)
    write(args.output / "sources-before.json", before)
    write(
        args.output / "workload.json", {name: schedule(name) for name in args.workloads}
    )
    directory = args.output / "states"
    directory.mkdir()
    command, environment = server_configuration(
        root, args.checkpoint, directory, args.port, native_mode=args.native_mode
    )
    write(args.output / "command.json", command)
    stopped, samples = threading.Event(), []

    def monitor():
        while not stopped.is_set():
            try:
                samples.append(gpu_snapshot())
            except Exception as error:
                samples.append(dict(error=str(error)))
            stopped.wait(2)

    observer, process, result = (
        threading.Thread(target=monitor, daemon=True),
        None,
        dict(completed=False),
    )
    try:
        with (args.output / "server.log").open("w") as log:
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            observer.start()
            client = NativeClient(f"http://127.0.0.1:{args.port}", timeout=300)
            deadline = time.monotonic() + 300
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Server exited during startup")
                try:
                    client.capabilities()
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Server did not become ready")
                    time.sleep(1)
            result = run(args, client, directory)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        stopped.set()
        if observer.is_alive():
            observer.join(timeout=5)
        write(args.output / "gpu-samples.json", samples)
        after = sources(root, args.checkpoint)
        write(args.output / "sources-after.json", after)
        result.update(
            source_unchanged=before == after,
            timing_acceptance=False,
            shared_gpu_at_start=bool(first["processes"]),
        )
        write(args.output / "results.json", result)
    if not result["source_unchanged"]:
        raise SystemExit("Source changed during execution")


if __name__ == "__main__":
    main()
