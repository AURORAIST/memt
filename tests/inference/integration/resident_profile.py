"""Profile full resident model serving; never manufacture an offload advantage.

Read-off is a diagnostic ablation with different semantics, not a valid speedup
baseline. Shared GPUs require opt-in and never establish performance acceptance.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from importlib import metadata
from pathlib import Path

from memt_stack.inference.client import NativeClient, load_chat_format
from tools.resident_profile import read_trace


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def profile_command(client, path, payload):
    # SGLang's native profiler endpoints return plain text, unlike MemT control.
    request = urllib.request.Request(
        client.base_url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read().decode()


def gpu_snapshot():
    def query(kind, fields):
        result = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                f"--query-{kind}={fields}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        return [line.strip() for line in result.splitlines() if line.strip()]

    return dict(
        time_unix=time.time(),
        gpu=query("gpu", "name,memory.total,memory.used,memory.free,utilization.gpu"),
        processes=query("compute-apps", "pid,process_name,used_gpu_memory"),
    )


def sources(root, checkpoint):
    source = root / "src/memt_stack/inference"
    files = [
        p
        for directory in ("memt_stack.inference", "tests", "tools", "patches", "benchmarks")
        for p in (source / directory).rglob("*")
        if p.suffix in (".py", ".patch", ".json")
    ]
    files += [
        checkpoint / name
        for name in (
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "chat_template.jinja",
        )
        if (checkpoint / name).exists()
    ]
    files += list(checkpoint.glob("*.safetensors"))
    native = Path(importlib.util.find_spec("sglang").origin).parent
    files += list((native / "srt").rglob("*.py"))
    result = {}
    for path in sorted(set(files)):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(4 << 20):
                digest.update(block)
        result[str(path)] = digest.hexdigest()
    return result


def digest(client, session, lease, directory, name):
    result = client.control(
        session, "export", lease=lease, file=name, encoding="qwen-text-raw-v1"
    )
    from safetensors.torch import load_file

    # Metadata/file serialization order is not a tensor content identity.
    return {
        key: hashlib.sha256(value.numpy().tobytes()).hexdigest()
        for key, value in load_file(directory / result["file"]).items()
    }


def server_configuration(root, checkpoint, directory, port, *, native_mode="eager"):
    command = [
        sys.executable,
        str(root / "tests/inference/integration/resident_profile_server.py"),
        "--model-path",
        str(checkpoint),
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--state-directory",
        str(directory),
        "--state-layout",
        "paged",
        "--max-sessions-per-rank",
        "16",
        "--max-inflight-commits-per-rank",
        "2",
        "--host-state-capacity",
        "0",
        "--min-kv-tokens",
        "2048",
        "--max-total-tokens",
        "8192",
        "--max-running-requests",
        "4",
        "--max-prefill-tokens",
        "2048",
        "--prefill-max-requests",
        "4",
        "--context-length",
        "2048",
        "--mem-fraction-static",
        "0.35",
        "--max-mamba-cache-size",
        "32",
        "--attention-backend",
        "triton",
        "--random-seed",
        "42",
        "--dtype",
        "bfloat16",
        "--mamba-ssm-dtype",
        "float32",
        "--linear-attn-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--disable-custom-all-reduce",
        "--tp-size",
        "1",
        "--dp-size",
        "1",
        "--ep",
        "1",
    ]
    if native_mode not in {"eager", "decode_graph", "graphs", "memory_graph"}:
        raise ValueError("Unknown resident profiling mode")
    prefill, decode = native_mode in {"graphs", "memory_graph"}, native_mode != "eager"
    if prefill or decode:
        graph = dict(
            prefill=dict(
                backend="breakable" if prefill else "disabled",
                bs=[32, 64, 128, 256, 512],
            ),
            decode=dict(backend="breakable" if decode else "disabled", bs=[1, 4]),
        )
        command += ["--cuda-graph-config", json.dumps(graph)]
    environment = dict(
        os.environ,
        PYTHONPATH=str(root / "src"),
        MEMT_NUMERICS="strict",
        MEMT_RESIDENT_PROFILE="1",
        MEMT_NO_AUTOTUNE="1",
        CUDA_VISIBLE_DEVICES="0",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        MEMT_EXPERIMENT_PREFILL_GRAPH=str(int(prefill)),
        MEMT_EXPERIMENT_DECODE_GRAPH=str(int(decode)),
        MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH=str(int(native_mode == "memory_graph")),
        MEMT_EXPERIMENT_SLOT_READ=str(int(native_mode == "memory_graph")),
        MEMT_EXPERIMENT_PADDED_DECODE_QUERY=str(int(native_mode == "memory_graph")),
        SGLANG_DSV4_DETERMINISTIC_PROFILE="1",
        SGLANG_DSV4_MHC_FIXED_SPLITS="1",
        SGLANG_DSV4_ISOLATE_PREFILL_DECODE="1",
        SGLANG_DSV4_MOE_COMBINE_FP32="1",
        MEMT_WARMUP_DECODE_BATCHES="1,4",
        MEMT_WARMUP_PREFILL_LENGTHS="64,512",
    )
    return command, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--port", type=int, default=30203)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile-repeats", type=int, default=2)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Explicit frozen source copy for an equal-protocol baseline",
    )
    parser.add_argument(
        "--native-mode",
        choices=["eager", "decode_graph", "graphs", "memory_graph"],
        default="eager",
    )
    args = parser.parse_args()
    if min(args.repeats, args.profile_repeats) < 1:
        parser.error("Positive repeat counts required")
    args.checkpoint, args.output = args.checkpoint.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    root = (args.source_root or Path(__file__).resolve().parents[3]).resolve()
    initial = gpu_snapshot()
    write(args.output / "preflight.json", initial)
    if initial["processes"] and not args.allow_shared_gpu:
        raise SystemExit(
            "GPU is shared; use explicit exploratory opt-in or an idle window"
        )
    before = sources(root, args.checkpoint)
    write(args.output / "sources-before.json", before)
    directory = args.output / "states"
    directory.mkdir()
    command, environment = server_configuration(
        root, args.checkpoint, directory, args.port, native_mode=args.native_mode
    )
    write(args.output / "command.json", command)
    samples, stopped = [], threading.Event()

    def monitor():
        while not stopped.is_set():
            try:
                samples.append(gpu_snapshot())
            except (OSError, subprocess.CalledProcessError) as error:
                samples.append(dict(error=str(error), time_unix=time.time()))
            stopped.wait(2)

    observer = threading.Thread(target=monitor, daemon=True)
    process, result = None, dict(completed=False)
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
                    raise RuntimeError("Resident server exited; see server.log")
                try:
                    client.capabilities()
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Resident server startup timeout")
                    time.sleep(1)
            from transformers import AutoTokenizer

            formatting, _ = load_chat_format(
                args.checkpoint,
                tokenizer=AutoTokenizer.from_pretrained(
                    args.checkpoint, local_files_only=True
                ),
                chat_template_kwargs={"enable_thinking": False},
            )
            # Preserve the full question/chat suffix; report actual token counts.
            prompts = {
                length: formatting.prompt(
                    [
                        dict(
                            role="user",
                            content="Tree. " * max(1, (length - 36) // 3)
                            + "Count from one to thirty, separated by spaces.",
                        )
                    ]
                )
                for length in (64, 512)
            }
            document = formatting.document(
                "The garden has red flowers and green trees. " * 80
            )[:512]
            session = client.create_session("resident-profile")
            try:
                with client.lease(session) as lease:
                    client.commit(session, document, lease=lease)
                    cells = []
                    for label, read, length, commit in [
                        ("query_on_short", True, 64, False),
                        ("query_off_short", False, 64, False),
                        ("query_on_long", True, 512, False),
                        ("commit", True, 512, True),
                    ]:
                        client.control(
                            session, "memory_read", lease=lease, enabled=read
                        )

                        def request():
                            if commit:
                                return client.commit(session, document, lease=lease)
                            return client.query(
                                session,
                                prompts[length],
                                lease=lease,
                                max_new_tokens=32,
                                sampling={"temperature": 0},
                            )

                        for _ in range(3):
                            request()
                        start_state = digest(
                            client,
                            session,
                            lease,
                            directory,
                            label + "-before.safetensors",
                        )
                        unprofiled = []
                        for _ in range(args.repeats):
                            start = time.perf_counter()
                            value = request()
                            unprofiled.append(
                                dict(
                                    http_ms=(time.perf_counter() - start) * 1000,
                                    output_ids=value.get("output_ids")
                                    if isinstance(value, dict)
                                    else None,
                                )
                            )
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
                            profiled_outputs = []
                            for _ in range(args.profile_repeats):
                                value = request()
                                profiled_outputs.append(
                                    value.get("output_ids")
                                    if isinstance(value, dict)
                                    else None
                                )
                        finally:
                            profile_command(client, "/stop_profile", {})
                        trace_files = sorted(trace_dir.rglob("*.trace.json*"))
                        if not trace_files:
                            raise RuntimeError("Profiler did not export a trace")
                        traces = [
                            dict(file=str(path), **read_trace(path))
                            for path in trace_files
                        ]
                        allocation = client._http("/memt/resident_profile", None)
                        if allocation["host_backed"] or allocation["external_storage"]:
                            raise RuntimeError(
                                "This experiment requires resident GPU state"
                            )
                        end_state = digest(
                            client,
                            session,
                            lease,
                            directory,
                            label + "-after.safetensors",
                        )
                        if not commit and start_state != end_state:
                            raise RuntimeError("Query changed published state")
                        cells.append(
                            dict(
                                label=label,
                                memory_read=read,
                                operation="commit" if commit else "query",
                                input_tokens=len(
                                    document if commit else prompts[length]
                                ),
                                samples=unprofiled,
                                median_http_ms=statistics.median(
                                    row["http_ms"] for row in unprofiled
                                ),
                                query_state_unchanged=None
                                if commit
                                else start_state == end_state,
                                published_state_before=start_state,
                                published_state_after=end_state,
                                profiled_output_ids=profiled_outputs,
                                allocation=allocation,
                                traces=traces,
                            )
                        )
                        write(args.output / "cells.json", cells)
                result = dict(
                    completed=True,
                    cells=cells,
                    capabilities=client.capabilities(),
                    server_info=client._http("/server_info", None),
                    dependencies={
                        name: metadata.version(name)
                        for name in ("torch", "sglang", "transformers")
                    },
                )
            finally:
                client.close(session)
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
            measurement_scope="Annotated eager, serial, fully resident serving; exploratory attribution only",
            read_off_is_different_semantics=True,
            shared_gpu_at_start=bool(initial["processes"]),
        )
        write(args.output / "results.json", result)
    if not result["source_unchanged"]:
        raise SystemExit("Source changed during the run")


if __name__ == "__main__":
    main()
