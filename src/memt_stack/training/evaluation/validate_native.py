"""Tensor consistency check, not a benchmark scorer or answer-quality metric."""
import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from memt_stack.training.artifacts import dump, read_json, sha256
from memt_stack.training.benchmarks import get_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--phase-directory", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    sys.path.insert(0, str(Path(config["memt_repo"]) / "src"))
    from memt_stack.training.train.native import training_model
    torch.set_num_threads(4)
    model = training_model(args.checkpoint, base=config["adaptation"]["base_checkpoint"])
    users = {user.key: user for user in get_benchmark(config).evaluation_users()}
    inference = read_json(args.phase_directory / "inference.json")
    checks = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        limit = config["evaluation"].get("alignment_user_limit")
        groups = inference["groups"] if limit is None else inference["groups"][:limit]
        if not groups:
            raise ValueError("At least one user must be checked for native alignment")
        for group in groups:
            reference = model.encode_histories([users[group["group"]].history])
            path = Path(group["snapshot"])
            if not path.is_absolute():
                path = args.phase_directory / "states" / path
            observed = load_file(path)
            for index, expected in reference.items():
                actual = observed[f"memory.{index}"].to("cuda").float()
                difference = actual - expected.float()
                relative_l2 = float(difference.norm() / expected.float().norm().clamp_min(1e-12))
                checks.append({"group": group["group"], "layer": index, "snapshot_sha256": sha256(path),
                               "relative_l2_error": relative_l2, "max_absolute_error": float(difference.abs().max())})
    result = {"passed": bool(checks) and all(row["relative_l2_error"] < 0.05 for row in checks),
              "checked_users": len(groups), "total_evaluation_users": len(inference["groups"]),
              "scope": "Full-history training-writer versus native SGLang snapshot, BF16 numerical consistency; not an answer quality score",
              "relative_l2_limit": 0.05, "checks": checks}
    dump(args.phase_directory / "native-alignment.json", result)
    print(result)
    if not result["passed"]:
        raise RuntimeError("Native/training memory states disagree; do not proceed to baseline scoring")


if __name__ == "__main__":
    main()
