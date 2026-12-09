"""Prepare a configured public dataset and record its exact input files."""
import argparse
from pathlib import Path

from memt_training.benchmarks import get_benchmark
from memt_training.artifacts import dump, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = get_benchmark(read_json(args.config)).prepare()
    dump(args.output, manifest)
    print(f"Prepared {manifest['dataset']}; selected users: {manifest['selected_users']}")


if __name__ == "__main__":
    main()
