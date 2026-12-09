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
    # Each session must complete exactly once per round, with its own tenant.
    # Counts alone permit a missing tenant to be hidden by duplicated rows.
    owners = {"a1": "a", "a2": "a", "b1": "b"}
    require(value["sessions"] == len(owners) and value["tenants"] == 2,
            "Unexpected competition topology")
    expected = {(i, name) for i in range(value["rounds"]) for name in owners}
    seen = set()
    for row in value["rows"]:
        key = (row["round"], row["session"])
        require(key in expected and key not in seen, "Duplicate or unexpected request evidence")
        require(row["tenant"] == owners[row["session"]], "Incorrect tenant attribution")
        require(math.isfinite(row["wall_ms"]) and row["wall_ms"] >= 0,
                "Invalid wall latency")
        require(isinstance(row["output_ids"], list)
                and all(type(token) is int for token in row["output_ids"]),
                "Invalid query output evidence")
        seen.add(key)
    require(seen == expected, "Incomplete request evidence")
    samples = value["resource_samples"]
    require([row["round"] for row in samples] == list(range(value["rounds"])),
            "Missing or duplicate resource samples")
    for sample in samples:
        require(all(sample[k] == 0 for k in ("hbm_bytes", "prepared_writers", "uncertain_permits")),
                "Round did not retire all execution owners")
        require(all(math.isfinite(sample[k]) and sample[k] >= 0
                    for k in ("ssd_bytes", "host_bytes")), "Invalid backing sample")
    extended = joint and value["rounds"] >= 100
    if extended:
        require(value["rebuild_commits"] == len(owners) * value["rounds"],
                "Extended soak did not rebuild every state")
        require(value["stable_ssd_bytes"] > 0 and all(
            row["ssd_bytes"] == value["stable_ssd_bytes"] for row in samples
        ), "Published SSD footprint drifted during extended soak")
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
    return {"rounds": value["rounds"], "latency_by_tenant": value["latency_by_tenant"],
            "rebuild_commits": value["rebuild_commits"], "extended_soak_passed": extended}


def collect(directory, sha, run_id):
    result = {"git_sha": sha, "run_id": run_id}
    result["qwen_checkpoint"] = checkpoint(directory / "u3-coordinated-checkpoint.json", sha, run_id)
    result["serial_http"] = http(directory / "u35-coordinated-http.json", sha, run_id, joint=False)
    result["joint_http"] = http(directory / "u36-coordinated-http.json", sha, run_id, joint=True)
    deepseek = directory / "u3-deepseek-checkpoint.json"
    result["deepseek_checkpoint"] = checkpoint(deepseek, sha, run_id, deepseek=True) if deepseek.exists() else None
    result["qwen_baseline_evidence_passed"] = True
    result["extended_soak_rounds"] = result["joint_http"]["rounds"]
    result["extended_soak_passed"] = result["joint_http"]["extended_soak_passed"]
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
