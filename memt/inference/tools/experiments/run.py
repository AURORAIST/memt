"""Run one E1-E8 experiment: python -m tools.experiments.run e4 [args...]."""

import importlib
import sys

COMMANDS = {
    "e1": "e1_capacity",
    "e2": "e2_crossover",
    "e3": "e3_ablation",
    "e4": "e4_fidelity",
    "e5": "e5_crash",
    "e6": "e6_storage",
    "e7": "e7_sensitivity",
    "e8": "e8_trace_baseline",
    "u7": "u7_matrix",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print("usage: python -m tools.experiments.run {%s} [args...]" % ",".join(COMMANDS))
        return 2
    module = importlib.import_module(f"tools.experiments.{COMMANDS[argv[0]]}")
    return module.main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
