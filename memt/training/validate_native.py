"""CLI entry point; implementation lives in memt_stack.training.evaluation.validate_native."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from memt_stack.training.evaluation.validate_native import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
