"""Launch an isolated experiment server from the verified local deployment."""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=project / "outputs")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--max-sessions-per-rank", type=int, default=8)
    parser.add_argument("--max-running-requests", type=int, default=4)
    parser.add_argument("--max-inflight-commits-per-rank", type=int, default=1)
    parser.add_argument("--state-directory", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        not 1 <= args.port <= 65535
        or min(
            args.max_sessions_per_rank,
            args.max_running_requests,
            args.max_inflight_commits_per_rank,
        )
        < 1
    ):
        parser.error(
            "port must be 1–65535; session/request/commit limits must be positive"
        )
    sys.path.insert(0, str(project / "training"))
    from artifacts import checkpoint_digest, native_checkpoint, read_json

    root = args.run_root.resolve()
    pointer = read_json(root / "deployed.json")
    run = Path(pointer["run_directory"])
    report = read_json(run / "report.json")
    config = read_json(run / "config.json")
    if report["stages"].get("after", {}).get("status") != "complete":
        raise RuntimeError("Deployment has not passed native-client verification")
    checkpoint = config["trained_checkpoint"]
    native_checkpoint(checkpoint)
    if (
        not args.dry_run
        and checkpoint_digest(checkpoint)
        != report["stages"]["after"]["result"]["checkpoint_sha256"]
    ):
        raise RuntimeError("Checkpoint changed since verification")
    values = dict(
        config["server"],
        python=sys.executable,
        checkpoint=checkpoint,
        port=str(args.port),
        state_directory=str(
            (args.state_directory or run / f"experiment-states-{args.port}").resolve()
        ),
    )
    argv = [part.format_map(values) for part in config["server"]["argv"]]
    overrides = {
        "--host": "127.0.0.1",
        "--max-sessions-per-rank": str(args.max_sessions_per_rank),
        "--max-running-requests": str(args.max_running_requests),
        "--max-inflight-commits-per-rank": str(args.max_inflight_commits_per_rank),
    }
    for flag, value in overrides.items():
        if flag in argv:
            argv[argv.index(flag) + 1] = value
        else:
            argv.extend([flag, value])
    if args.dry_run:
        print(
            json.dumps(
                {"argv": argv, "command": shlex.join(argv)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    env = dict(os.environ)
    for name, default in {
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "MEMT_NO_AUTOTUNE": "1",
        "MEMT_EXPERIMENT_PREFILL_GRAPH": "0",
        "MEMT_EXPERIMENT_DECODE_GRAPH": "0",
        "MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH": "0",
    }.items():
        env.setdefault(name, default)
    source = str(project / "inference")
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    os.chdir(source)
    os.execvpe(argv[0], argv, env)


if __name__ == "__main__":
    main()
