"""Analyze complete paired trials; reject incomplete or mixed runs."""
import argparse
import json
from pathlib import Path

from .control import MODES, mode_order
from .schema import SCHEMA_VERSION, summarize


def analyze_run(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    completion = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    if completion["run_id"] != manifest["run_id"]:
        raise ValueError("completion marker mismatch")
    groups = {mode: [] for mode in MODES}
    environment = None
    for trial in range(manifest["repeats"]):
        for position, mode in enumerate(mode_order(trial)):
            path = root / "measured" / mode / f"{trial:04d}.json"
            s = json.loads(path.read_text(encoding="utf-8"))
            expected = {"run_id": manifest["run_id"], "phase": "measured",
                        "trial": trial, "position": position, "mode": mode,
                        "git_sha": manifest["git_sha"], "device": manifest["device"],
                        "workload": manifest["workload"], "smoke": manifest["smoke"]}
            if (any(s.get(k) != v for k, v in expected.items())
                    or s.get("status") != "ok" or s.get("profiled")
                    or s.get("schema_version") != SCHEMA_VERSION
                    or not s.get("output_verified")):
                raise ValueError(f"invalid or mismatched sample: {path}")
            if environment is None:
                environment = s["environment"]
            if s["environment"] != environment:
                raise ValueError("environment changed within paired run")
            groups[mode].append(s)
    def total(s):
        return s["execution_seconds"] + s["commit_seconds"]
    modes = {}
    for mode, samples in groups.items():
        modes[mode] = {
            "execution_seconds": summarize([s["execution_seconds"] for s in samples]),
            "commit_seconds": summarize([s["commit_seconds"] for s in samples]),
            "execution_commit_seconds": summarize([total(s) for s in samples]),
            "replica_upload_bytes": summarize([s["execution_counters"]["upload_bytes"]
                                              for s in samples]),
        }
    pairs = {}
    for base, candidate in (("fifo-serial", "vabp-serial"),
                            ("fifo-pipe2", "vabp-pipe2"),
                            ("fifo-serial", "fifo-pipe2"),
                            ("vabp-serial", "vabp-pipe2")):
        paired = list(zip(groups[base], groups[candidate]))
        pairs[base + "_vs_" + candidate] = {
            "paired_speedup": summarize([total(a) / total(b) for a, b in paired]),
            "paired_upload_bytes_saved": summarize([
                a["execution_counters"]["upload_bytes"] -
                b["execution_counters"]["upload_bytes"] for a, b in paired]),
        }
    return {"manifest": manifest, "environment": environment,
            "modes": modes, "comparisons": pairs,
            "formal_claim_authorized": False}


def analyze(root):
    root = Path(root)
    return [analyze_run(p.parent) for p in sorted(root.rglob("manifest.json"))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root), indent=2))
