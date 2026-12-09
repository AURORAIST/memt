"""Serve the last native-client-verified checkpoint using the original launcher."""
import argparse
import os
from pathlib import Path

from memt_training.artifacts import checkpoint_digest, native_checkpoint, read_json


def serve(run_root):
    root = Path(run_root)
    pointer = read_json(root / "deployed.json") if (root / "deployed.json").exists() else read_json(root / "report.json")
    run = Path(pointer["run_directory"])
    report = read_json(run / "report.json")
    config = read_json(run / "config.json")
    if report["stages"].get("after", {}).get("status") != "complete":
        raise RuntimeError("The trained checkpoint has not passed native-client inference")
    checkpoint = config["trained_checkpoint"]
    native_checkpoint(checkpoint)
    if checkpoint_digest(checkpoint) != report["stages"]["after"]["result"]["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed since native-client verification")
    values = dict(config["server"], python=config["python"], checkpoint=checkpoint,
                  port=str(config["deployment"]["port"]), state_directory=str(run / "deployed-states"))
    argv = [part.format_map(values) for part in config["server"]["argv"]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
               MEMT_NO_AUTOTUNE="1", MEMT_EXPERIMENT_PREFILL_GRAPH="0", MEMT_EXPERIMENT_DECODE_GRAPH="0", MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH="0")
    source = str(Path(config["memt_repo"]) / "inference")
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    os.chdir(source)
    os.execvpe(argv[0], argv, env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    serve(parser.parse_args(argv).run_root)


if __name__ == "__main__":
    raise SystemExit(main())
