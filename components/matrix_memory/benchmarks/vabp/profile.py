"""One isolated CUPTI run; never mix profiler latency with timing samples."""
import argparse
import json
import sys
from pathlib import Path

from .runner import MODES, git_sha, run_sample
from .schema import save_sample
from .workloads import Workload


def validate_reference(sample, commit):
    if (sample.get("status") != "ok" or not sample.get("output_verified")
            or sample.get("profiled", False) or sample.get("git_sha") != commit
            or not sample.get("device", "").startswith("cuda")
            or sample.get("mode") not in MODES):
        raise ValueError("need a successful unprofiled CUDA sample from current commit")
    workload = Workload(**sample["workload"])
    if (sample["pool_bytes"] != workload.pool_bytes
            or sample["residency_bytes"] != workload.residency_bytes):
        raise ValueError("reference budget mismatch")
    return workload


def check_profile(reference, measured, summary, workload):
    expected_h2d = reference["execution_counters"]["upload_bytes"]
    expected_d2h = workload.tiles * workload.page_bytes
    if (measured["execution_counters"]["upload_bytes"] != expected_h2d
            or measured["dispatch_order"] != reference["dispatch_order"]
            or measured["environment"] != reference["environment"]):
        raise RuntimeError("profiled execution differs from reference")
    if summary["bytes"] != {"h2d": expected_h2d, "d2h": expected_d2h}:
        raise RuntimeError("physical bytes disagree with expected execution")
    if not summary["counts"]["kernel"]:
        raise RuntimeError("missing kernel activity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cupti-dll", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("existing CUPTI collector supports Windows x64 CUDA Toolkit 12.6 only")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    commit = git_sha()
    workload = validate_reference(reference, commit)
    args.out.mkdir(parents=True, exist_ok=False)
    trace_path = args.out / "trace.json"
    from tests.execution.examples.cuda_overlap_trace import CuptiTrace
    expected_h2d = reference["execution_counters"]["upload_bytes"]
    expected_d2h = workload.tiles * workload.page_bytes
    try:
        with CuptiTrace(args.cupti_dll, trace_path) as trace:
            measured = run_sample(
                workload, reference["mode"], reference["device"], commit=commit,
                trace_window=lambda: trace.window(
                    "execution", expected_h2d_bytes=expected_h2d,
                    expected_d2h_bytes=expected_d2h))
        summary = json.loads(trace_path.read_text(encoding="utf-8"))["summary"]["execution"]
        check_profile(reference, measured, summary, workload)
        measured["physical_h2d_bytes"] = summary["bytes"]["h2d"]
        measured["physical_d2h_bytes"] = summary["bytes"]["d2h"]
        measured["device_timeline"] = summary
        measured["reference"] = str(args.reference.resolve())
        save_sample(args.out / "profile.json", measured)
    except Exception as error:
        save_sample(args.out / "failure.json", {"status": "failed", "profiled": True,
                    "git_sha": commit, "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    main()
