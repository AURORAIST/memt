"""Generate a multidimensional cost report from a resource-events JSONL file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memt_stack.matrix_memory.observability.cost_model import (
    build_resource_cost_report,
)
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    ledger = ResourceCostLedger.read_jsonl(args.events)
    report = build_resource_cost_report(ledger)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
