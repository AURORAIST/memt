"""Native resident radix: published-version hits, isolation and exact recompute."""

import argparse
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from resident_profile import digest, gpu_snapshot, server_configuration, sources, write

from memt_stack.inference.client import NativeClient, load_chat_format


def audit(client):
    return client._http("/memt/resident_profile", None)


def verify(args, client, directory):
    from transformers import AutoTokenizer

    formatting, _ = load_chat_format(
        args.checkpoint,
        tokenizer=AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True),
        chat_template_kwargs={"enable_thinking": False},
    )
    assert client.capabilities()["memory_prefix_cache"]["enabled"] == args.cache
    checkpoint_chunk = (
        audit(client)["native_prefix_cache"]["checkpoint_chunk_tokens"]
        if args.cache
        else 1
    )
    rows, sessions, leases = [], [], {}
    results_lock = threading.Lock()
    concurrent_progress = None
    base = list(
        formatting.prompt(
            [
                dict(
                    role="user",
                    content="Remember the stored code and explain: "
                    + "alpha beta gamma " * 36,
                )
            ]
        )
    )
    tail = base[-3:]

    def state(session, label):
        return digest(
            client, session, leases[session], directory, label + ".safetensors"
        )

    def query(
        session,
        label,
        ids,
        *,
        minimum=0,
        miss=False,
        tokens=1,
        check_state=True,
        barrier=None,
    ):
        before = state(session, label + "-before") if check_state else None
        if barrier is not None:
            barrier.wait(timeout=60)
        started = time.perf_counter()
        value = client.query(
            session,
            ids,
            lease=leases[session],
            max_new_tokens=tokens,
            sampling={"temperature": 0},
        )
        wall_ms = (time.perf_counter() - started) * 1000
        after = state(session, label + "-after") if check_state else None
        assert before == after, (label, "query mutated memory")
        cached = value["meta_info"].get("cached_tokens", 0)
        if args.cache:
            minimum = minimum // checkpoint_chunk * checkpoint_chunk
            assert cached >= minimum, (label, cached, minimum)
            assert cached % checkpoint_chunk == 0, (label, cached, checkpoint_chunk)
            if miss:
                assert cached == 0, (label, cached)
        else:
            assert cached == 0, (label, cached)
        row = dict(
            label=label,
            session=sessions.index(session),
            input_ids=ids,
            output_ids=value["output_ids"],
            cached_tokens=cached,
            required_cached_tokens=minimum,
            wall_ms=wall_ms,
            published_before=before,
            published_after=after,
            state_checked=check_state,
        )
        with results_lock:
            rows.append(row)
            write(args.output / "queries.json", rows)
        return row

    try:
        with ExitStack() as stack:
            a = client.create_session("radix-a")
            sessions.append(a)
            leases[a] = stack.enter_context(client.lease(a))
            client.commit(
                a,
                formatting.document("The stored code is cobalt and number is 73."),
                lease=leases[a],
            )
            original = state(a, "a-original")
            query(a, "a_seed", base, miss=True)
            query(a, "a_hit", base + tail, minimum=len(base))
            query(a, "a_decode", base + tail, minimum=len(base), tokens=8)
            b = client.create_session("radix-b", source=a, source_lease=leases[a])
            sessions.append(b)
            leases[b] = stack.enter_context(client.lease(b))
            assert state(b, "b-original") == original
            # Identical content cloned into a distinct server-owned session
            # must not borrow the first owner's prefix namespace.
            query(b, "b_owner_seed", base, miss=True)
            query(b, "b_hit", base + tail, minimum=len(base))
            if not args.smoke:
                client.control(a, "begin", lease=leases[a], transaction="private")
                client.commit(
                    a,
                    formatting.document("Private code is amber."),
                    lease=leases[a],
                    transaction="private",
                )
                query(
                    a,
                    "during_private_write",
                    base + tail + tail,
                    minimum=len(base),
                    check_state=False,
                )
                client.control(a, "abort", lease=leases[a], transaction="private")
                query(a, "after_abort", base + tail, minimum=len(base))
                assert state(a, "after-abort") == original
                client.commit(
                    a,
                    formatting.document("The new stored code is vermilion."),
                    lease=leases[a],
                )
                query(a, "after_publish", base + tail, miss=True)
                query(b, "b_after_a_publish", base + tail + tail, minimum=len(base))
                filename = "radix-import.safetensors"
                client.control(
                    b,
                    "export",
                    lease=leases[b],
                    file=filename,
                    encoding=formatting.encoding,
                )
                before_import = state(a, "before-import")
                client.control(
                    a, "begin", lease=leases[a], transaction="import-private"
                )
                client.control(
                    a,
                    "import",
                    lease=leases[a],
                    transaction="import-private",
                    file=filename,
                    encoding=formatting.encoding,
                )
                query(
                    a,
                    "during_import",
                    base + tail + tail,
                    minimum=len(base + tail),
                    check_state=False,
                )
                client.control(
                    a, "abort", lease=leases[a], transaction="import-private"
                )
                query(
                    a,
                    "after_import_abort",
                    base + tail + tail + tail,
                    minimum=len(base + tail),
                )
                assert state(a, "after-import-abort") == before_import
                with client.transaction(a, lease=leases[a]) as txn:
                    client.control(
                        a,
                        "import",
                        lease=leases[a],
                        transaction=txn,
                        file=filename,
                        encoding=formatting.encoding,
                    )
                query(a, "after_import_publish", base + tail, miss=True, tokens=8)
                assert state(a, "after-import-publish") == original
                client.control(b, "memory_read", lease=leases[b], enabled=False)
                query(b, "read_mask_off", base + tail, miss=True)
                client.commit(
                    b,
                    formatting.document("Memory changes while reading stays disabled."),
                    lease=leases[b],
                )
                query(
                    b,
                    "read_off_after_publish",
                    base + tail + tail,
                    minimum=len(base + tail),
                )
                client.control(b, "memory_read", lease=leases[b], enabled=True)
                query(b, "read_mask_on_after_publish", base + tail, miss=True)
                query(
                    b, "read_mask_on_hit", base + tail + tail, minimum=len(base + tail)
                )
                client.control(a, "reset", lease=leases[a])
                query(a, "after_reset", base + tail, miss=True)
                query(
                    b,
                    "b_after_a_reset",
                    base + tail + tail + tail,
                    minimum=len(base + tail),
                )
                target = query(
                    a, "before_eviction", base + tail + tail, minimum=len(base + tail)
                )
                before_pressure = state(a, "before-pressure")
                for index in range(args.pressure):
                    ids = list(
                        formatting.prompt(
                            [
                                dict(
                                    role="user",
                                    content=f"Unique cold prefix {index}: "
                                    + "delta epsilon " * 36,
                                )
                            ]
                        )
                    )
                    query(a, f"pressure_{index}", ids, check_state=False)
                recomputed = query(
                    a, "after_eviction", base + tail + tail, miss=args.pressure > 32
                )
                assert target["output_ids"] == recomputed["output_ids"]
                assert state(a, "after-pressure") == before_pressure
                for name, source in [("radix-c", a), ("radix-d", b)]:
                    session = client.create_session(
                        name, source=source, source_lease=leases[source]
                    )
                    sessions.append(session)
                    leases[session] = stack.enter_context(client.lease(session))
                for index, session in enumerate(sessions):
                    query(session, f"concurrent_seed_{index}", base)
                before_batch = audit(client)
                barrier = threading.Barrier(4)

                def concurrent(item):
                    index, session = item
                    return query(
                        session,
                        f"concurrent_{index}",
                        base + tail,
                        minimum=len(base),
                        tokens=32,
                        barrier=barrier,
                    )

                with ThreadPoolExecutor(max_workers=4) as executor:
                    list(executor.map(concurrent, enumerate(sessions)))
                after_batch = audit(client)
                concurrent_progress = dict(
                    native_batch_steps={
                        k: v - before_batch["native_batch_steps"].get(k, 0)
                        for k, v in after_batch["native_batch_steps"].items()
                    },
                    actual_graph_replays={
                        k: v - before_batch["actual_graph_replays"][k]
                        for k, v in after_batch["actual_graph_replays"].items()
                    },
                )
                assert concurrent_progress["native_batch_steps"].get("4", 0) > 0
            observation = audit(client)
            metrics = observation["native_prefix_cache"]
            if args.cache:
                native = metrics
                assert native["kind"] in {"MambaRadixCache", "UnifiedRadixCache"}
                assert native["supports_mamba"]
                assert 0 <= native["cached_mamba_states"] <= native["mamba_slots_total"]
            return dict(
                completed=True,
                queries=rows,
                allocation=observation,
                metrics=metrics,
                cache=args.cache,
                native_mode=args.native_mode,
                pressure=args.pressure,
                smoke=args.smoke,
                checked_query_states_unchanged=True,
                state_checked_queries=sum(row["state_checked"] for row in rows),
                private_and_pressure_block_boundaries_checked=not args.smoke,
                concurrent_progress=concurrent_progress,
            )
    finally:
        for session in reversed(sessions):
            client.close(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument(
        "--native-mode", choices=["eager", "memory_graph"], default="eager"
    )
    parser.add_argument("--pressure", type=int, default=40)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--port", type=int, default=30223)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    args = parser.parse_args()
    if args.pressure < 0:
        parser.error("Nonnegative pressure required")
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    root = (args.source_root or Path(__file__).resolve().parents[3]).resolve()
    first = gpu_snapshot()
    write(args.output / "preflight.json", first)
    if first["processes"] and not args.allow_shared_gpu:
        raise SystemExit("Shared GPU: explicit exploratory opt-in required")
    before = sources(root, args.checkpoint)
    write(args.output / "sources-before.json", before)
    directory = args.output / "states"
    directory.mkdir()
    command, environment = server_configuration(
        root, args.checkpoint, directory, args.port, native_mode=args.native_mode
    )
    environment["MEMT_EXPERIMENT_NATIVE_RADIX_CACHE"] = "0"
    command += [
        "--page-size",
        "1",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--mamba-track-interval",
        "4096",
    ]
    if args.cache:
        command += ["--enable-memory-prefix-cache"]
    write(args.output / "command.json", command)
    stopped = threading.Event()
    samples = []

    def monitor():
        while not stopped.is_set():
            samples.append(gpu_snapshot())
            stopped.wait(2)

    observer = threading.Thread(target=monitor, daemon=True)
    result = dict(completed=False)
    process = None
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
            result = verify(args, client, directory)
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
            shared_gpu=bool(first["processes"]),
        )
        write(args.output / "results.json", result)
    if not result["source_unchanged"]:
        raise SystemExit("Sources changed during run")


if __name__ == "__main__":
    main()
