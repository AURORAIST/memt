"""Compare all three launch scripts using one local Qwen checkpoint on one GPU.

Each script receives identical rank, precision, capacity and kernel options.
The live HTTP oracle compares generated tokens, scores and FP32 state hashes,
including commit/publish/abort, cloning, reset and safetensors import/export.
This verifies launcher/runtime convergence; it does not validate Flash/Pro
model architectures or their production multi-GPU configurations.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from state_runtime_regression import run as run_lifecycle

ROOT = Path(__file__).resolve().parents[3] / "memt/inference"


def wait_ready(process, url, timeout):
    deadline = time.monotonic() + timeout
    heartbeat = 0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited during startup: {process.returncode}")
        try:
            with urlopen(url + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        if time.monotonic() >= heartbeat:
            print("Waiting for isolated smoke server", flush=True)
            heartbeat = time.monotonic() + 20
        time.sleep(0.5)
    raise TimeoutError("Smoke server did not become ready")


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def run(
    checkpoint,
    output,
    port,
    timeout,
    *,
    profiles,
    state_layout,
    compare=None,
    matrix_buffers=0,
    tenants=False,
):
    output.mkdir(parents=True, exist_ok=True)
    common = [
        "--tp-size",
        "1",
        "--ep",
        "1",
        "--dp-size",
        "1",
        "--max-sessions-per-rank",
        "4",
        "--max-inflight-commits-per-rank",
        "1",
        "--min-kv-tokens",
        "64",
        "--max-total-tokens",
        "4096",
        "--max-running-requests",
        "2",
        "--max-prefill-tokens",
        "2048",
        "--context-length",
        "4096",
        "--mem-fraction-static",
        "0.35",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--linear-attn-backend",
        "triton",
        "--mamba-ssm-dtype",
        "float32",
        "--moe-runner-backend",
        "triton",
        "--random-seed",
        "42",
        "--state-layout",
        state_layout,
    ]
    if matrix_buffers:
        common.extend(
            [
                "--matrix-hbm-bytes",
                str(256 << 20),
                "--matrix-host-bytes",
                str(128 << 20),
                "--matrix-window-bytes",
                "524288",
                "--matrix-buffers",
                str(matrix_buffers),
                "--matrix-max-tokens",
                "2048",
            ]
        )
    reference = None if compare is None else json.loads(compare.read_text())
    if tenants:
        common.extend(
            [
                "--json-model-override-args",
                json.dumps(
                    {
                        "memt_runtime": {
                            "tenants": [
                                ["big", 256 << 20, 512 << 20, None],
                                ["small", 256 << 20, 64 << 20, None],
                            ],
                            "tenant_budget_bytes": 1 << 30,
                            "tenant_default_id": "big",
                            "tenant_sessions": [["tenant-validation-b", "small"]],
                        }
                    }
                ),
            ]
        )
    results = {}
    for profile in profiles:
        states = output / f"{profile}-states"
        states.mkdir(exist_ok=True)
        environment = dict(os.environ)
        environment.update(
            CUDA_VISIBLE_DEVICES="0",
            MEMT_PYTHON=sys.executable,
            MEMT_PORT=str(port),
            MEMT_STATE_DIRECTORY=str(states),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONHASHSEED="0",
        )
        script = ROOT / f"start_memt_{profile}.sh"
        print(f"Starting {script.name} with the shared Qwen checkpoint", flush=True)
        with (output / f"{profile}-server.log").open("w") as log:
            process = subprocess.Popen(
                ["sh", str(script), str(checkpoint), *common],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                url = f"http://127.0.0.1:{port}"
                wait_ready(process, url, timeout)
                observed = run_lifecycle(
                    url,
                    checkpoint,
                    states,
                    session_prefix="tenant-validation-" if tenants else None,
                )
                if tenants:
                    with urlopen(url + "/memt/metrics", timeout=10) as response:
                        metrics = response.read().decode()
                    assert "memt_fair_served_total" in metrics
                    (output / f"{profile}-metrics.txt").write_text(metrics)
                if reference is None:
                    reference = observed
                if observed != reference:
                    raise AssertionError(
                        f"{profile}: snapshots, tokens or scores differ"
                    )
                (output / f"{profile}-observations.json").write_text(
                    json.dumps(observed, ensure_ascii=False, indent=2) + "\n"
                )
                results[profile] = dict(
                    passed=True,
                    snapshots=len(observed["snapshots"]),
                    scored_queries=len(observed["queries"]),
                )
                print(
                    f"Passed {profile}: exact snapshots, tokens and scores", flush=True
                )
            finally:
                stop(process)
    report = dict(
        passed=True,
        checkpoint=str(checkpoint),
        common_options=common,
        profiles=results,
        state_layout=state_layout,
        compared_with=None if compare is None else str(compare),
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=31342)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--matrix-buffers", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--tenants", action="store_true")
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("nano", "flash", "pro"),
        default=["nano", "flash", "pro"],
    )
    parser.add_argument(
        "--state-layout", choices=("paged", "contiguous"), default="paged"
    )
    parser.add_argument(
        "--compare", type=Path, help="saved HTTP observations from another backend"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.checkpoint.resolve(),
                args.output.resolve(),
                args.port,
                args.startup_timeout,
                profiles=args.profiles,
                state_layout=args.state_layout,
                compare=args.compare,
                matrix_buffers=args.matrix_buffers,
                tenants=args.tenants,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
