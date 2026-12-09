"""Fail closed on missing, stale or incomplete Qwen U3 evidence.

Optional DeepSeek checkpoint and extended soak are separately recorded, not
silently credited by a green Qwen CI run. Uses only Python standard library.
"""
import argparse
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, sha, run_id):
    value = json.loads(path.read_text())
    require(value.get("git_sha") == sha and value.get("run_id") == run_id,
            f"Stale or foreign evidence: {path.name}")
    return value


def checkpoint(path, sha, run_id, *, deepseek=False):
    value = read(path, sha, run_id)
    require((value["model_type"] == "memt_deepseek_v4") == deepseek,
            f"Wrong checkpoint family: {path.name}")
    require(len(value["layers"]) >= 2 and value["turns_per_tenant"] >= 2,
            "Insufficient checkpoint coverage")
    for arm in (value, value["joint_forward"]):
        comparison = arm["comparison"]
        require(comparison["passed"] is True
                and math.isfinite(comparison["max_abs_difference"])
                and comparison["max_abs_difference"] == 0
                and comparison["atol"] == 0, "Checkpoint comparison not exact")
        metrics = arm["metrics"]
        require(metrics["tenant_quota_rejection"] is True, "Quota test missing")
        require(all(metrics["failure_probe"].get(key) is True for key in (
            "published_unchanged", "ssd_returned", "hbm_physically_freed",
            "unknown_work_quarantined", "new_forward_blocked",
        )), "Fault isolation evidence incomplete")
    require(value["joint_forward"]["metrics"]["multi_sample_layers"] > 0,
            "No actual joint memory forwards")
    return {"model_type": value["model_type"], "device": value["device"],
            "layers": value["layers"], "max_abs_difference": 0}


def http(path, sha, run_id, *, joint):
    value = read(path, sha, run_id)
    require(value["passed"] is True and value["joint_forward_required"] is joint,
            "Wrong HTTP acceptance mode")
    require(value["abort_preserved_query_output"] is True
            and value["online_cancel_preserved_both_tenants"] is True,
            "Cancellation or abort evidence missing")
    require(value["tenants"] >= 2 and value["sessions"] >= 3,
            "Insufficient tenant/session count")
    require(value["rounds"] >= (8 if joint else 3), "Too few competition rounds")
    require(len(value["rows"]) == value["sessions"] * value["rounds"],
            "Incomplete request evidence")
    active, end = value["active"], value["after_close"]
    require(active["memt_ready_peak_competing_tenants"] >= 2, "No cross-tenant competition")
    if joint:
        require(active["memt_coordinated_batch_layers_total"] > 0, "No joint HTTP forward")
    for key in ("memt_fair_active", "memt_fair_queued", "memt_fair_uncertain_active",
                "memt_coordinated_hbm_allocated_bytes", "memt_coordinated_prepared_writers",
                "memt_coordinated_host_actual_bytes", "memt_coordinated_ssd_actual_bytes",
                "memt_coordinated_host_committed_bytes", "memt_coordinated_ssd_committed_bytes",
                "memt_coordinated_frozen"):
        require(end[key] == 0, f"Nonzero final resource: {key}")
    require(end["memt_coordinated_idle"] == 1, "Worker not idle after close")
    return {"rounds": value["rounds"], "latency_by_tenant": value["latency_by_tenant"]}


def collect(directory, sha, run_id):
    result = {"git_sha": sha, "run_id": run_id}
    result["qwen_checkpoint"] = checkpoint(directory / "u3-coordinated-checkpoint.json", sha, run_id)
    result["serial_http"] = http(directory / "u35-coordinated-http.json", sha, run_id, joint=False)
    result["joint_http"] = http(directory / "u36-coordinated-http.json", sha, run_id, joint=True)
    deepseek = directory / "u3-deepseek-checkpoint.json"
    result["deepseek_checkpoint"] = checkpoint(deepseek, sha, run_id, deepseek=True) if deepseek.exists() else None
    result["qwen_baseline_evidence_passed"] = True
    result["extended_soak_rounds"] = result["joint_http"]["rounds"]
    result["extended_soak_passed"] = result["extended_soak_rounds"] >= 100
    result["full_u3_evidence_passed"] = bool(
        result["deepseek_checkpoint"] and result["extended_soak_passed"]
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-full", action="store_true")
    args = p.parse_args()
    result = collect(args.directory, args.sha, args.run_id)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.require_full and not result["full_u3_evidence_passed"]:
        raise SystemExit("Full U3 evidence incomplete: DeepSeek and/or extended soak missing")


if __name__ == "__main__":
    main()
