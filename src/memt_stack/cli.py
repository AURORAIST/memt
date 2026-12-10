"""Unified ``memt-stack`` command line entry point.

Subcommands are thin dispatchers so that ``--help`` and ``--version`` stay
cheap and do not import torch or SGLang.
"""

from __future__ import annotations

import argparse
import importlib
import sys

from memt_stack import __version__

COMMANDS = {
    "matrix-memory": ("memt_stack.matrix_memory.__main__", "main"),
    "serve": ("memt_stack.inference.launch", "main"),
    "client": ("memt_stack.inference.client.__main__", "main"),
    "train": ("memt_stack.training.pipeline.flow", "main"),
    "deploy": ("memt_stack.training.serving.serve", "main"),
    "dashboard": ("memt_stack.dashboard.server", "main"),
    "state-service": ("memt_stack.state_service.main", "main"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="memt-stack", description=__doc__)
    parser.add_argument("--version", action="version", version=f"memt-stack {__version__}")
    parser.add_argument("command", choices=sorted(COMMANDS), help="subcommand to run")
    args, rest = parser.parse_known_args(argv)
    module_name, function_name = COMMANDS[args.command]
    function = getattr(importlib.import_module(module_name), function_name)
    return function(rest) or 0


if __name__ == "__main__":
    raise SystemExit(main())
