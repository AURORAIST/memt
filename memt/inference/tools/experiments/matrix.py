"""Run the fixed publication matrix: Qwen2 main results, Qwen3.5 appendix.

The main model runs E1-E7. The appendix model runs E4 (fidelity) and E6
(storage) so hybrid-GDN portability is reported without pretending that the
memory+KV arms apply to it.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from .common import DEFAULT_MODEL, INFERENCE_DIR, SECOND_MODEL


def command(experiment, model):
    base = [sys.executable, "-m", "tools.experiments.run", experiment]
    if experiment == "e6":
        return base + ["--models", model]
    return base + ["--model", model]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-model", default=DEFAULT_MODEL)
    parser.add_argument("--appendix-model", default=SECOND_MODEL)
    parser.add_argument(
        "--main",
        default="e1,e2,e3,e4,e5,e6,e7",
        help="comma-separated experiments for the main model",
    )
    parser.add_argument(
        "--appendix",
        default="e4,e6",
        help="comma-separated experiments for the appendix model",
    )
    parser.add_argument("--only", default="", help="run only this experiment")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    plan = []
    for experiment in [item for item in args.main.split(",") if item]:
        plan.append((experiment, args.main_model))
    for experiment in [item for item in args.appendix.split(",") if item]:
        plan.append((experiment, args.appendix_model))
    if args.only:
        plan = [item for item in plan if item[0] == args.only]

    for experiment, model in plan:
        cmd = command(experiment, model)
        print(f"[matrix] {experiment} <- {Path(model).name}", flush=True)
        if args.dry_run:
            print(" ".join(cmd), flush=True)
            continue
        result = subprocess.run(cmd, cwd=INFERENCE_DIR)
        if result.returncode:
            raise SystemExit(
                f"[matrix] {experiment} on {Path(model).name} failed "
                f"with {result.returncode}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
