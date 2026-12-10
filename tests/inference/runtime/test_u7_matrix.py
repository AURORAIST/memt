"""U7 规格骨架：清单、轮转、dry-run 与 skeleton 判定（纯 CPU）。"""

import importlib.util
import json
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "memt" / "inference" / "tools" / "experiments" / "u7_matrix.py"

REQUIRED = {
    "native_resident",
    "u3_joint",
    "no_cross_request",
    "residency",
    "host_vabp",
    "pipeline",
    "cot",
    "combined",
}
CHECKPOINT_ARMS = (
    "u3_joint",
    "residency",
    "residency_vabp",
    "pipeline",
    "residency_cot",
    "combined",
    "no_cross_request",
)


def _module():
    spec = importlib.util.spec_from_file_location("u7_matrix", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _http_fairness(served=None):
    served = served or {"a": 150.0, "b": 150.0}
    return {
        "passed": True,
        "served_by_tenant": served,
        "timeouts_by_tenant": {tenant: 0.0 for tenant in served},
        "total_served": sum(served.values()),
        "normalized_service_gap_observed": 0.0,
    }


def _sweep_entry(multiplier, ablation):
    return {
        "multiplier": multiplier,
        "pool_bytes": int(1000 * multiplier),
        "pinned_bytes": int(100 * multiplier),
        "status": "passed",
        "budgets": ablation["budgets"],
        "repeats": ablation["repeats"],
        "order": ablation["order"],
        "arms": ablation["arms"],
    }


def _checkpoint_payload(repeats=3, passed=True, checkpoint=None):
    budgets = {"hbm": 1000, "host": 1000, "ssd": 1000}
    arms = {}
    for index, name in enumerate(CHECKPOINT_ARMS):
        runs = [
            {
                "workload_ms": 10.0 + index + repeat,
                "comparison": {
                    "passed": passed,
                    "max_abs_difference": 0.0,
                    "atol": 0.0,
                },
                "raw_work": {"a": (1, 2, 3, 4, 5, 6, 7, 8)},
                "budgets": budgets,
                "h2d_bytes": 100 * (repeat + 1),
                "d2h_bytes": 50 * (repeat + 1),
            }
            for repeat in range(repeats)
        ]
        arms[name] = {
            "runs": runs,
            "median_workload_ms": median(run["workload_ms"] for run in runs),
            "median_h2d_bytes": median(run["h2d_bytes"] for run in runs),
            "median_d2h_bytes": median(run["d2h_bytes"] for run in runs),
        }
    order = {
        str(repeat): list(CHECKPOINT_ARMS)[repeat % len(CHECKPOINT_ARMS):]
        + list(CHECKPOINT_ARMS)[: repeat % len(CHECKPOINT_ARMS)]
        for repeat in range(repeats)
    }
    payload = {
        "checkpoint": str(checkpoint) if checkpoint else None,
        "u4_ablation": {
            "budgets": budgets,
            "repeats": repeats,
            "order": order,
            "arms": arms,
        },
    }
    if not checkpoint:
        payload.pop("checkpoint")
    return payload


def test_manifest_fixes_matrix_rotation_and_claim_policy(tmp_path):
    module = _module()
    manifest = module.build_manifest(
        tmp_path / "checkpoint", tmp_path / "out", repeats=3, http_rounds=100
    )

    assert manifest["status"] == manifest["claim_level"] == "skeleton"
    assert {arm["id"] for arm in manifest["arms"]} == REQUIRED
    assert manifest["repeats"] == 3
    order = [arm["id"] for arm in manifest["arms"]]
    assert manifest["rotation"]["0"] == order
    assert manifest["rotation"]["1"] == order[1:] + order[:1]
    assert manifest["rotation"]["2"] == order[2:] + order[:2]
    for rotated in manifest["rotation"].values():
        assert sorted(rotated) == sorted(order)
    assert manifest["environment"]["python"]
    assert manifest["environment"]["checkpoint"].endswith("checkpoint")
    command = manifest["commands"]["checkpoint"]
    assert command[command.index("--u4-repeats") + 1] == "3"
    assert command[command.index("--u4-budget-multipliers") + 1] == "0.5,1,1.5"
    assert manifest["controls"]["budget_multipliers"] == [0.5, 1.0, 1.5]
    assert "u6-fairness.json" in manifest["deliverables"]["fairness"]


def test_dry_run_writes_manifest_and_commands_without_running(tmp_path):
    module = _module()
    checkpoint = tmp_path / "checkpoint"
    output = tmp_path / "out"

    module.main(
        [
            "run",
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(output),
            "--repeats",
            "3",
            "--dry-run",
        ]
    )

    assert (output / "u7-manifest.json").is_file()
    commands = json.loads((output / "u7-commands.json").read_text(encoding="utf-8"))
    assert set(commands) == {"checkpoint", "http", "u6_fairness"}
    assert not (output / "u7-checkpoint.json").exists()
    manifest = json.loads((output / "u7-manifest.json").read_text(encoding="utf-8"))
    assert manifest["claim_level"] == "skeleton"


def test_report_stays_skeleton_when_strong_baseline_is_missing(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    payload = _checkpoint_payload(repeats=3)
    payload["u4_ablation"]["arms"].pop("no_cross_request")
    _write(tmp_path / "u7-checkpoint.json", payload)

    report = module.build_report(tmp_path)

    assert report["status"] == "incomplete"
    assert report["claim_level"] == "skeleton"
    assert report["performance_claim"] == "skeleton"
    assert report["mechanism_claim"] == "incomplete"
    assert report["baseline_completeness"]["missing"] == ["no_cross_request"]
    assert report["arms"]["u3_joint"]["status"] == "passed"
    assert report["repeats"]["observed"]["u3_joint"] == 3
    assert report["figures"]["benefit_decomposition"]["baseline"] == "u3_joint"
    assert report["figures"]["budget_latency"]["status"] == "unavailable"


def test_report_requires_three_repeats_before_statistical_claim(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    _write(
        tmp_path / "u7-checkpoint.json",
        _checkpoint_payload(repeats=2, checkpoint=tmp_path / "checkpoint"),
    )
    _write(
        tmp_path / "u7-http.json",
        {
            "passed": True,
            "rounds": 100,
            "goodput_requests_per_second": 1.5,
            "latency_by_tenant": {"a": {"ttlt_p50_ms": 10.0}},
            "grant_group_lanes": 4,
        },
    )

    report = module.build_report(tmp_path)

    assert report["claim_level"] == "skeleton"
    assert "residency" in report["baseline_completeness"]["missing"]
    assert report["repeats"]["observed"]["residency"] == 2


def test_report_promotes_only_with_all_artifacts(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    _write(
        tmp_path / "u7-checkpoint.json",
        _checkpoint_payload(repeats=3, checkpoint=tmp_path / "checkpoint"),
    )
    _write(
        tmp_path / "u7-http.json",
        {
            "passed": True,
            "rounds": 100,
            "goodput_requests_per_second": 1.5,
            "latency_by_tenant": {
                "a": {"ttlt_p50_ms": 10.0, "ttlt_p99_ms": 20.0},
                "b": {"ttlt_p50_ms": 11.0, "ttlt_p99_ms": 21.0},
            },
            "grant_group_lanes": 4,
            "grant_group_dual_layers": 2,
            "joint_forward_required": True,
            "fairness": _http_fairness(),
        },
    )
    _write(
        tmp_path / "u6-fairness.json",
        {
            "status": "passed",
            "claim_level": "verified",
            "http_fairness": _http_fairness(),
        },
    )

    report = module.build_report(tmp_path)

    assert report["status"] == "complete"
    assert report["claim_level"] == "statistical"
    assert report["performance_claim"] == "statistical"
    assert report["baseline_completeness"]["missing"] == []
    assert report["http"]["status"] == "passed"
    assert report["http"]["activation"]["grant_group_lanes"] == 4
    assert report["fairness"]["claim_level"] == "verified"
    assert report["figures"]["tenant_fairness"]["u6_claim_level"] == "verified"
    assert (tmp_path / "u7-report.json").is_file()


def _write_valid_http(tmp_path, *, rounds=100):
    _write(
        tmp_path / "u7-http.json",
        {
            "passed": True,
            "rounds": rounds,
            "goodput_requests_per_second": 1.5,
            "latency_by_tenant": {
                "a": {"ttlt_p50_ms": 10.0},
                "b": {"ttlt_p50_ms": 11.0},
            },
            "grant_group_lanes": 4,
            "joint_forward_required": True,
        },
    )


def test_report_rejects_tampered_or_stale_medians(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    payload = _checkpoint_payload(repeats=3, checkpoint=tmp_path / "checkpoint")
    payload["u4_ablation"]["arms"]["residency"]["median_workload_ms"] += 1.0
    _write(tmp_path / "u7-checkpoint.json", payload)
    _write_valid_http(tmp_path)

    report = module.build_report(tmp_path)

    assert report["claim_level"] == "skeleton"
    assert report["validation"]["ok"] is False
    assert any(
        "residency median_workload_ms" in error
        for error in report["validation"]["errors"]
    )


def test_report_rejects_path_rotation_budget_and_round_mismatch(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    payload = _checkpoint_payload(repeats=3, checkpoint=tmp_path / "other")
    payload["u4_ablation"]["order"]["1"] = list(
        reversed(payload["u4_ablation"]["order"]["1"])
    )
    payload["u4_ablation"]["arms"]["pipeline"]["runs"][0]["budgets"] = {
        "hbm": 1,
        "host": 1,
        "ssd": 1,
    }
    _write(tmp_path / "u7-checkpoint.json", payload)
    _write_valid_http(tmp_path, rounds=50)

    report = module.build_report(tmp_path)

    errors = " | ".join(report["validation"]["errors"])
    assert report["claim_level"] == "skeleton"
    assert "checkpoint 路径" in errors
    assert "臂顺序" in errors
    assert "资源预算" in errors
    assert "HTTP rounds" in errors


def test_fairness_artifact_is_recorded_from_junit(tmp_path):
    module = _module()
    (tmp_path / "u6-junit.xml").write_text(
        '<testsuites><testsuite tests="13" failures="0" errors="0" skipped="0" />'
        "</testsuites>",
        encoding="utf-8",
    )
    payload = module._record_fairness(tmp_path)
    assert payload["status"] == "passed"
    # 只有 CPU 用例通过时不能冒充在线公平性证据。
    assert payload["claim_level"] == "junit_only"
    assert payload["tests"] == 13
    assert json.loads((tmp_path / "u6-fairness.json").read_text())["status"] == "passed"

    _write(
        tmp_path / "u7-http.json",
        {"fairness": _http_fairness()},
    )
    verified = module._record_fairness(tmp_path)
    assert verified["claim_level"] == "verified"
    assert verified["http_fairness"]["served_by_tenant"] == {"a": 150.0, "b": 150.0}
    assert "u7-http.json" in verified["sources"]

    (tmp_path / "u6-junit.xml").write_text(
        '<testsuites><testsuite tests="13" failures="1" errors="0" skipped="0" />'
        "</testsuites>",
        encoding="utf-8",
    )
    failed = module._record_fairness(tmp_path)
    assert failed["status"] == "failed"
    assert failed["claim_level"] == "skeleton"


def test_report_requires_http_fairness_evidence(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    _write(
        tmp_path / "u7-checkpoint.json",
        _checkpoint_payload(repeats=3, checkpoint=tmp_path / "checkpoint"),
    )
    _write_valid_http(tmp_path)
    _write(
        tmp_path / "u6-fairness.json",
        {"status": "passed", "claim_level": "junit_only"},
    )

    report = module.build_report(tmp_path)

    assert report["claim_level"] == "skeleton"
    assert any(
        "HTTP 公平性证据" in error for error in report["validation"]["errors"]
    )


def test_budget_sweep_fills_budget_latency_figure(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    payload = _checkpoint_payload(repeats=3, checkpoint=tmp_path / "checkpoint")
    ablation = payload["u4_ablation"]
    ablation["budget_sweep"] = [
        _sweep_entry(0.5, ablation),
        _sweep_entry(1.0, ablation),
        _sweep_entry(1.5, ablation),
    ]
    _write(tmp_path / "u7-checkpoint.json", payload)

    report = module.build_report(tmp_path)

    figure = report["figures"]["budget_latency"]
    assert figure["status"] == "available"
    assert [point["multiplier"] for point in figure["points"]] == [0.5, 1.0, 1.5]
    assert figure["points"][0]["median_workload_ms_by_arm"]["u3_joint"] > 0
    # host_vabp/cot 是展示名，必须映射回 checkpoint 的 residency_vabp/residency_cot。
    assert figure["points"][0]["median_workload_ms_by_arm"]["host_vabp"] is not None
    assert figure["points"][0]["median_workload_ms_by_arm"]["cot"] is not None
    assert not any(
        "预算" in error for error in report["validation"]["errors"]
    )


def test_report_rejects_budget_multiplier_mismatch(tmp_path):
    module = _module()
    manifest = module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=3)
    _write(tmp_path / "u7-manifest.json", manifest)
    payload = _checkpoint_payload(repeats=3, checkpoint=tmp_path / "checkpoint")
    ablation = payload["u4_ablation"]
    ablation["budget_sweep"] = [
        _sweep_entry(0.5, ablation),
        _sweep_entry(1.0, ablation),
    ]
    _write(tmp_path / "u7-checkpoint.json", payload)

    report = module.build_report(tmp_path)

    assert any(
        "预算倍数与 manifest 不一致" in error
        for error in report["validation"]["errors"]
    )


def test_manifest_rejects_invalid_repeats(tmp_path):
    module = _module()
    with pytest.raises(ValueError):
        module.build_manifest(tmp_path / "checkpoint", tmp_path, repeats=0)
