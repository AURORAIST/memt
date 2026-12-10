"""U7 可复现实验矩阵骨架：清单、执行器与结果汇总。

本模块只建立 U7 的规格骨架，不宣称论文级结论：
- ``manifest`` 固定 baseline/消融矩阵、3 次重复与轮转顺序、环境清单与命令；
- ``run --dry-run`` 只写清单与命令，不执行真实实验；
- ``report`` 区分“机制激活证明”和“统计性能结论”，缺少 3 次重复或强基线时
  只能输出 ``claim_level=skeleton``。

真实运行依赖 CUDA checkpoint 与在线服务；CPU 单元测试只覆盖清单、轮转、
汇总与 skeleton 判定。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SCHEMA_VERSION = 1
REQUIRED_REPEATS = 3
DEFAULT_HTTP_ROUNDS = 100
DEFAULT_URL = "http://127.0.0.1:31000"
# 2.0x 会触发 COT 候选跨层保留与组授权孤儿检查的已知冲突（见 review 限制），
# 本轮采用 0.5/1.0/1.5 三个预算点，0.5x 作为真实下界失败点保留。
DEFAULT_BUDGET_MULTIPLIERS = (0.5, 1.0, 1.5)
INPUT_SEED = 20261209

CHECKPOINT_SCRIPT = "tests/inference/integration/coordinated_checkpoint.py"
HTTP_SCRIPT = "tests/inference/integration/coordinated_http.py"
U6_TEST = "tests/inference/runtime/test_u6_fairness.py"

# 固定矩阵：oracle 只做数值参照，不作为同预算性能基线。
ARMS = (
    {
        "id": "native_resident",
        "kind": "oracle",
        "source": "checkpoint",
        "role": "原生 resident 数值 oracle；不参与同预算性能排序",
        "ablation": None,
    },
    {
        "id": "u3_joint",
        "kind": "baseline",
        "source": "checkpoint",
        "role": "GMMR U3 joint 同预算基线",
        "ablation": "u3_joint",
    },
    {
        "id": "no_cross_request",
        "kind": "strong_baseline",
        "source": "checkpoint",
        "role": "无跨请求共享 / 无候选写回执行路径",
        "ablation": "no_cross_request",
    },
    {
        "id": "residency",
        "kind": "ablation",
        "source": "checkpoint",
        "role": "驻留窗口复用",
        "ablation": "residency",
    },
    {
        "id": "host_vabp",
        "kind": "ablation",
        "source": "checkpoint",
        "role": "Host/Head VABP 版本感知预取",
        "ablation": "residency_vabp",
    },
    {
        "id": "pipeline",
        "kind": "ablation",
        "source": "checkpoint",
        "role": "双窗口流水深度",
        "ablation": "pipeline",
    },
    {
        "id": "cot",
        "kind": "ablation",
        "source": "checkpoint",
        "role": "多候选 COT 写回",
        "ablation": "residency_cot",
    },
    {
        "id": "combined",
        "kind": "ablation",
        "source": "checkpoint",
        "role": "residency + VABP + pipeline + COT 组合",
        "ablation": "combined",
    },
)

REQUIRED_PERFORMANCE_ARMS = tuple(
    arm["id"]
    for arm in ARMS
    if arm["kind"] in ("baseline", "strong_baseline", "ablation")
)

# manifest 臂名 -> checkpoint u4_ablation 键名（host_vabp/cot 是展示名）。
ARM_ABLATIONS = {
    arm["id"]: arm["ablation"] for arm in ARMS if arm["ablation"] is not None
}

# 与 coordinated_checkpoint.u4_ablation 的插入顺序一致，用于校验轮转记录。
CHECKPOINT_ARM_ORDER = (
    "u3_joint",
    "residency",
    "residency_vabp",
    "pipeline",
    "residency_cot",
    "combined",
    "no_cross_request",
)


def _git_sha(root):
    configured = os.environ.get("GITHUB_SHA")
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _safe_version(module):
    try:
        imported = __import__(module)
    except Exception:
        return None
    return getattr(imported, "__version__", None)


def environment(checkpoint):
    """硬件/软件清单；缺失的可选依赖只记为 ``None``。"""
    root = Path(__file__).resolve().parents[4]
    checkpoint = Path(checkpoint)
    inventory = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "git_sha": _git_sha(root),
        "checkpoint": str(checkpoint),
        "torch": _safe_version("torch"),
        "sglang": _safe_version("sglang"),
        "numpy": _safe_version("numpy"),
        "cuda_available": None,
        "gpu_name": None,
    }
    try:
        import torch

        inventory["cuda_available"] = bool(torch.cuda.is_available())
        if inventory["cuda_available"]:
            inventory["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    config_path = checkpoint / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            config = {}
        else:
            inventory["model_type"] = config.get("model_type")
            inventory["hidden_size"] = config.get("hidden_size")
            inventory["num_heads"] = config.get("num_attention_heads")
    return inventory


def rotated_order(arm_ids, repeat):
    """每次重复轮转臂顺序，降低固定顺序偏差。"""
    values = list(arm_ids)
    if not values:
        return []
    shift = repeat % len(values)
    return values[shift:] + values[:shift]


def build_manifest(
    checkpoint,
    output_dir,
    *,
    repeats=REQUIRED_REPEATS,
    http_rounds=DEFAULT_HTTP_ROUNDS,
    url=DEFAULT_URL,
    layer_count=2,
    atol=0.0,
    budget_multipliers=DEFAULT_BUDGET_MULTIPLIERS,
):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(http_rounds) is not int or http_rounds < 1:
        raise ValueError("http_rounds must be a positive integer")
    multipliers = tuple(float(value) for value in budget_multipliers)
    if not multipliers or any(value <= 0 for value in multipliers):
        raise ValueError("budget_multipliers must be positive")
    output = Path(output_dir)
    checkpoint = Path(checkpoint)
    arm_ids = [arm["id"] for arm in ARMS]
    checkpoint_output = output / "u7-checkpoint.json"
    http_output = output / "u7-http.json"

    checkpoint_command = [
        sys.executable,
        CHECKPOINT_SCRIPT,
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(checkpoint_output),
        "--layer-count",
        str(layer_count),
        "--atol",
        str(atol),
        "--u4-ablation",
        "--u4-repeats",
        str(repeats),
        "--u4-budget-multipliers",
        ",".join(f"{value:g}" for value in multipliers),
    ]
    http_command = [
        sys.executable,
        HTTP_SCRIPT,
        "--url",
        url,
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(http_output),
        "--joint",
        "--rounds",
        str(http_rounds),
    ]
    u6_command = [
        sys.executable,
        "-m",
        "pytest",
        U6_TEST,
        "-q",
        f"--junitxml={output / 'u6-junit.xml'}",
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "skeleton",
        "claim_level": "skeleton",
        "checkpoint": str(checkpoint),
        "output_dir": str(output),
        "repeats": repeats,
        "http_rounds": http_rounds,
        "url": url,
        "rotation": {
            str(repeat): rotated_order(arm_ids, repeat) for repeat in range(repeats)
        },
        "environment": environment(checkpoint),
        "controls": {
            "same_checkpoint": True,
            "same_inputs": True,
            "input_seed": INPUT_SEED,
            "same_budget": "每个 checkpoint 臂使用同一 pool/pinned/backing 预算",
            "same_slo": "同一 HTTP 轮次与并发形状",
            "same_trace": "同一 checkpoint 输入与 HTTP 请求轨迹",
            "layer_count": layer_count,
            "atol": atol,
            "budget_multipliers": list(multipliers),
        },
        "arms": [dict(arm) for arm in ARMS],
        "commands": {
            "checkpoint": checkpoint_command,
            "http": http_command,
            "u6_fairness": u6_command,
        },
        "deliverables": {
            "manifest": str(output / "u7-manifest.json"),
            "checkpoint": str(checkpoint_output),
            "http": str(http_output),
            "fairness": str(output / "u6-fairness.json"),
            "report": str(output / "u7-report.json"),
        },
        "claim_policy": (
            "机制激活与统计性能分开报告；缺少 3 次重复、任一消融臂或强基线时，"
            "claim_level 只能是 skeleton，不得宣称论文级结论。"
        ),
    }


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _record_fairness(output, http=None):
    """把 U6 pytest 结果与在线 HTTP 公平性快照固化为 u6-fairness.json。

    只有纯 CPU 的 U6 用例通过时仍标记 ``junit_only``；``verified`` 要求
    真实 HTTP 报告同时提供多租户服务计数窗口。
    """
    output = Path(output)
    payload = {"status": "failed", "claim_level": "skeleton", "sources": [U6_TEST]}
    junit_passed = False
    junit = output / "u6-junit.xml"
    if not junit.is_file():
        payload["reason"] = "缺少 u6-junit.xml"
    else:
        try:
            root = ET.parse(junit).getroot()
            suites = [root] if root.tag == "testsuite" else list(root)
            counts = {
                key: sum(int(suite.get(key, 0)) for suite in suites)
                for key in ("tests", "failures", "errors", "skipped")
            }
            payload.update(counts)
            junit_passed = bool(
                counts["tests"] and not counts["failures"] and not counts["errors"]
            )
        except (OSError, ET.ParseError, ValueError):
            payload["reason"] = "无法解析 u6-junit.xml"
    if http is None:
        http = _load_json(output / "u7-http.json")
    fairness = (http or {}).get("fairness")
    if isinstance(fairness, dict):
        payload["http_fairness"] = fairness
        payload["sources"].append("u7-http.json")
    if junit_passed and isinstance(fairness, dict) and fairness.get("passed") is True:
        payload.update(status="passed", claim_level="verified")
    elif junit_passed:
        payload.update(status="passed", claim_level="junit_only")
    _write_json(output / "u6-fairness.json", payload)
    return payload


def run_matrix(manifest, *, dry_run=False):
    """按清单执行命令；dry-run 只写命令文件，不触碰 GPU/服务。"""
    output = Path(manifest["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "u7-manifest.json", manifest)
    _write_json(output / "u7-commands.json", manifest["commands"])
    if dry_run:
        return {"status": "dry_run", "executed": [], "commands": manifest["commands"]}
    executed = []
    for name, command in manifest["commands"].items():
        subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[4])
        executed.append({"name": name, "command": command, "status": "passed"})
        if name == "u6_fairness":
            executed[-1]["fairness"] = _record_fairness(output)
    return {"status": "passed", "executed": executed}


def _load_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _summarize_checkpoint_arm(arm, checkpoint, repeats):
    if arm["source"] != "checkpoint" or arm["ablation"] is None:
        return None
    ablation = checkpoint.get("u4_ablation") if checkpoint else None
    if not ablation:
        return {
            "status": "missing",
            "repeats": 0,
            "reason": "u7-checkpoint.json 缺少 u4_ablation",
        }
    data = (ablation.get("arms") or {}).get(arm["ablation"])
    if not data:
        return {"status": "missing", "repeats": 0, "reason": "消融臂未运行"}
    runs = list(data.get("runs") or [])
    comparison_passed = all(
        (run.get("comparison") or {}).get("passed") is True for run in runs
    )
    max_diff = max(
        (
            float((run.get("comparison") or {}).get("max_abs_difference") or 0.0)
            for run in runs
        ),
        default=0.0,
    )
    enough = len(runs) >= repeats
    status = "passed" if enough and comparison_passed and runs else "incomplete"
    return {
        "status": status,
        "repeats": len(runs),
        "mechanism_activation": {
            "comparison_passed": comparison_passed,
            "max_abs_difference": max_diff,
        },
        "performance": {
            "median_workload_ms": data.get("median_workload_ms"),
            "median_h2d_bytes": data.get("median_h2d_bytes"),
            "median_d2h_bytes": data.get("median_d2h_bytes"),
        },
    }


def _http_summary(http):
    if not http:
        return {"status": "missing"}
    return {
        "status": "passed" if http.get("passed") else "failed",
        "goodput_requests_per_second": http.get("goodput_requests_per_second"),
        "latency_by_tenant": http.get("latency_by_tenant"),
        "activation": {
            "grant_group_layers": http.get("grant_group_layers"),
            "grant_group_lanes": http.get("grant_group_lanes"),
            "grant_group_dual_layers": http.get("grant_group_dual_layers"),
            "joint_forward_required": http.get("joint_forward_required"),
        },
        "latency_definition": http.get("latency_definition"),
    }


def _budget_latency(checkpoint):
    """把预算扫描固化为可绘制的预算-延迟点；缺失时保持 unavailable。"""
    ablation = (checkpoint or {}).get("u4_ablation") or {}
    points, failed = [], []
    for entry in ablation.get("budget_sweep") or []:
        if entry.get("status") != "passed":
            failed.append(
                {"multiplier": entry.get("multiplier"), "reason": entry.get("reason")}
            )
            continue
        points.append(
            {
                "multiplier": entry.get("multiplier"),
                "pool_bytes": entry.get("pool_bytes"),
                "pinned_bytes": entry.get("pinned_bytes"),
                "median_workload_ms_by_arm": {
                    arm_id: (
                        (
                            (entry.get("arms") or {}).get(
                                ARM_ABLATIONS.get(arm_id, arm_id)
                            )
                            or {}
                        ).get("median_workload_ms")
                    )
                    for arm_id in REQUIRED_PERFORMANCE_ARMS
                },
            }
        )
    points.sort(key=lambda item: float(item.get("multiplier") or 0))
    if len(points) < 2:
        return {
            "status": "unavailable",
            "reason": "需要至少两个成功的预算扫描点（同一 checkpoint 的多预算运行）",
        }
    figure = {
        "status": "available",
        "metric": "median_workload_ms",
        "points": points,
    }
    if failed:
        figure["failed"] = failed
    return figure


def _figure_data(arms, http, fairness, checkpoint=None):
    baseline = (arms.get("u3_joint") or {}).get("performance") or {}
    base_ms = baseline.get("median_workload_ms")
    bars = []
    for arm_id in REQUIRED_PERFORMANCE_ARMS:
        performance = (arms.get(arm_id) or {}).get("performance") or {}
        value = performance.get("median_workload_ms")
        if value is None:
            continue
        bars.append(
            {
                "arm": arm_id,
                "median_workload_ms": value,
                "delta_vs_u3_joint": (
                    None if not base_ms else (value - base_ms) / base_ms
                ),
            }
        )
    return {
        "benefit_decomposition": {
            "baseline": "u3_joint",
            "series": bars,
        },
        "ablation_bars": {
            "metric": "median_workload_ms",
            "series": bars,
        },
        "budget_latency": _budget_latency(checkpoint),
        "tenant_fairness": {
            "source": "u6-fairness.json" if fairness else "u7-http.json",
            "http_latency_by_tenant": (http or {}).get("latency_by_tenant"),
            "http_served_by_tenant": (
                ((http or {}).get("fairness") or {}).get("served_by_tenant")
            ),
            "http_sessions_by_tenant": (
                ((http or {}).get("fairness") or {}).get("sessions_by_tenant")
            ),
            "http_normalized_service_gap": (
                ((http or {}).get("fairness") or {}).get(
                    "normalized_service_gap_per_session",
                    ((http or {}).get("fairness") or {}).get(
                        "normalized_service_gap_observed"
                    ),
                )
            ),
            "u6_claim_level": (fairness or {}).get("claim_level"),
        },
    }


def _median_float(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _close(left, right):
    return (
        left is not None
        and right is not None
        and math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)
    )


def _validate_ablation_block(label, block, repeats, controls, errors, warnings):
    """校验一组消融臂：轮转顺序、重复次数、中位数、数值与预算。"""
    tag = f"{label} " if label else ""
    budgets = block.get("budgets")
    order = block.get("order")
    if isinstance(order, dict):
        for repeat, recorded in order.items():
            expected = rotated_order(CHECKPOINT_ARM_ORDER, int(repeat))
            if list(recorded) != expected:
                errors.append(f"{tag}重复 {repeat} 的臂顺序未按约定轮转")
    for name in CHECKPOINT_ARM_ORDER:
        data = (block.get("arms") or {}).get(name)
        if not data:
            errors.append(f"{tag}缺少消融臂 {name}")
            continue
        runs = list(data.get("runs") or [])
        if len(runs) != repeats:
            errors.append(f"{tag}{name} 运行次数 {len(runs)} != {repeats}")
        workloads = [run.get("workload_ms") for run in runs]
        if not workloads or any(
            value is None or float(value) <= 0 for value in workloads
        ):
            errors.append(f"{tag}{name} 存在无效 workload_ms")
        if not _close(
            _median_float([value for value in workloads if value is not None]),
            data.get("median_workload_ms"),
        ):
            errors.append(f"{tag}{name} median_workload_ms 与逐次运行不一致")
        for key, median_key in (
            ("h2d_bytes", "median_h2d_bytes"),
            ("d2h_bytes", "median_d2h_bytes"),
        ):
            values = [run.get(key) for run in runs if run.get(key) is not None]
            if values and not _close(_median_float(values), data.get(median_key)):
                errors.append(f"{tag}{name} {median_key} 与逐次运行不一致")
        atol = float(controls.get("atol") or 0.0)
        for run in runs:
            comparison = run.get("comparison") or {}
            difference = float(comparison.get("max_abs_difference") or 0.0)
            if comparison.get("passed") is not True:
                errors.append(f"{tag}{name} 存在未通过的数值比较")
            if difference > atol:
                errors.append(f"{tag}{name} 数值差异 {difference} 超过 atol={atol}")
            elif difference > 0:
                warnings.append(f"{tag}{name} 数值差异 {difference} 在 atol 内")
            run_budgets = run.get("budgets")
            if (
                budgets is not None
                and isinstance(run_budgets, dict)
                and run_budgets != budgets
            ):
                errors.append(f"{tag}{name} 资源预算与其他臂不一致")


def _validate_budget_sweep(ablation, controls, repeats, errors, warnings):
    """预算扫描必须与清单倍数一致；失败点要保留真实原因。"""
    sweep = ablation.get("budget_sweep")
    multipliers = controls.get("budget_multipliers")
    if sweep is None:
        if multipliers:
            warnings.append("缺少 u4_budget_sweep；预算-延迟图不可用")
        return
    if not isinstance(sweep, list) or not sweep:
        errors.append("u4_budget_sweep 不是非空列表")
        return
    observed = []
    for entry in sweep:
        multiplier = entry.get("multiplier")
        if multiplier is None:
            errors.append("u4_budget_sweep 存在缺少 multiplier 的预算点")
            continue
        observed.append(float(multiplier))
        if entry.get("status") != "passed":
            if not entry.get("reason"):
                errors.append(f"budget {multiplier}x 失败但未记录原因")
            else:
                warnings.append(f"budget {multiplier}x 失败：{entry['reason']}")
            continue
        if entry.get("pool_bytes") is None or entry.get("pinned_bytes") is None:
            errors.append(f"budget {multiplier}x 缺少预算大小")
        _validate_ablation_block(
            f"budget {multiplier}x", entry, repeats, controls, errors, warnings
        )
        if _close(multiplier, 1.0) and entry.get("budgets") != ablation.get("budgets"):
            errors.append("budget 1.0x 的资源预算与主消融不一致")
    if multipliers:
        expected = sorted(float(value) for value in multipliers)
        if sorted(observed) != expected:
            errors.append("u4_budget_sweep 的预算倍数与 manifest 不一致")
        if not any(_close(value, 1.0) for value in observed):
            errors.append("u4_budget_sweep 缺少 1.0x 基准点")


def _validate_artifacts(manifest, checkpoint, http, fairness):
    """交叉校验 artifact 与清单，防止陈旧/篡改/缺臂被当作有效统计。"""
    errors, warnings = [], []
    repeats = int(manifest.get("repeats") or REQUIRED_REPEATS)
    controls = manifest.get("controls") or {}
    environment = manifest.get("environment") or {}

    if checkpoint is None:
        errors.append("缺少 u7-checkpoint.json")
    else:
        expected_path = manifest.get("checkpoint")
        recorded_path = checkpoint.get("checkpoint")
        if expected_path and recorded_path and (
            Path(recorded_path).resolve() != Path(expected_path).resolve()
        ):
            errors.append("checkpoint 路径与 manifest 不一致")
        expected_sha = environment.get("git_sha")
        recorded_sha = checkpoint.get("git_sha")
        if expected_sha and recorded_sha and expected_sha != recorded_sha:
            errors.append("checkpoint git_sha 与 manifest 不一致")
        layers = checkpoint.get("layers")
        layer_count = controls.get("layer_count")
        if isinstance(layers, list) and layer_count and len(layers) != int(layer_count):
            errors.append("checkpoint 层数与 controls.layer_count 不一致")
        ablation = checkpoint.get("u4_ablation")
        if not ablation:
            errors.append("u7-checkpoint.json 缺少 u4_ablation")
        else:
            if int(ablation.get("repeats") or 0) != repeats:
                errors.append("u4_ablation.repeats 与 manifest 不一致")
            _validate_ablation_block("", ablation, repeats, controls, errors, warnings)
            _validate_budget_sweep(ablation, controls, repeats, errors, warnings)

    if http is None:
        errors.append("缺少 u7-http.json")
    else:
        if http.get("passed") is not True:
            errors.append("HTTP 报告未通过")
        expected_rounds = manifest.get("http_rounds")
        if (
            expected_rounds is not None
            and http.get("rounds") is not None
            and int(http["rounds"]) != int(expected_rounds)
        ):
            errors.append("HTTP rounds 与 manifest 不一致")
        latency = http.get("latency_by_tenant") or {}
        if len(latency) < 2:
            errors.append("HTTP 租户延迟少于 2 个租户")
        goodput = http.get("goodput_requests_per_second")
        if not goodput or float(goodput) <= 0:
            errors.append("HTTP goodput 非正")
        if http.get("joint_forward_required") is False:
            errors.append("HTTP 未启用 joint forward")

    if fairness is None:
        warnings.append("缺少 u6-fairness.json；公平性图回退到 HTTP 租户延迟")
    elif fairness.get("status") != "passed":
        errors.append("U6 fairness artifact 未通过")
    else:
        http_fairness = fairness.get("http_fairness")
        if not isinstance(http_fairness, dict):
            errors.append("u6-fairness.json 缺少 HTTP 公平性证据")
        else:
            served = http_fairness.get("served_by_tenant") or {}
            if len(served) < 2 or any(float(value) <= 0 for value in served.values()):
                errors.append("HTTP 公平性缺少两个租户的正向服务计数")
            if http_fairness.get("passed") is not True:
                errors.append("HTTP 公平性窗口未通过")
            latency_tenants = set((http or {}).get("latency_by_tenant") or {})
            if latency_tenants and set(served) != latency_tenants:
                errors.append("HTTP 公平性租户与租户延迟集合不一致")
            expected_rounds = manifest.get("http_rounds")
            if (
                expected_rounds is not None
                and float(http_fairness.get("total_served") or 0)
                < 2 * int(expected_rounds)
            ):
                errors.append("HTTP 公平性服务次数低于 2*rounds")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def build_report(output_dir):
    """汇总已有 artifact；缺少证据时明确降级为 skeleton。"""
    output = Path(output_dir)
    manifest = _load_json(output / "u7-manifest.json") or {}
    checkpoint = _load_json(output / "u7-checkpoint.json")
    http = _load_json(output / "u7-http.json")
    fairness = _load_json(output / "u6-fairness.json")
    repeats = int(manifest.get("repeats") or REQUIRED_REPEATS)
    validation = _validate_artifacts(manifest, checkpoint, http, fairness)

    arms = {}
    for arm in manifest.get("arms") or [dict(value) for value in ARMS]:
        arm_id = arm["id"]
        if arm["kind"] == "oracle":
            arms[arm_id] = {
                "status": "oracle",
                "repeats": 0,
                "reason": "数值 oracle；不作为同预算性能基线",
            }
        else:
            arms[arm_id] = (
                _summarize_checkpoint_arm(arm, checkpoint, repeats)
                or {"status": "missing", "repeats": 0}
            )

    missing = [
        arm_id
        for arm_id in REQUIRED_PERFORMANCE_ARMS
        if (arms.get(arm_id) or {}).get("status") != "passed"
    ]
    checkpoint_arms = tuple(REQUIRED_PERFORMANCE_ARMS)
    # 机制激活只需要“同一输入下数值一致 + 该臂真实跑过”，与重复次数无关；
    # 统计性能结论才要求 3 次重复和强基线。
    atol = float((manifest.get("controls") or {}).get("atol") or 0.0)
    mechanism_confirmed = bool(checkpoint_arms) and all(
        (arms.get(arm_id, {}).get("repeats") or 0) > 0
        and arms[arm_id]["mechanism_activation"]["comparison_passed"] is True
        and arms[arm_id]["mechanism_activation"]["max_abs_difference"] <= atol
        for arm_id in checkpoint_arms
    )
    performance_statistical = (
        not missing
        and _http_summary(http)["status"] == "passed"
        and validation["ok"]
    )
    claim_level = "skeleton" if not performance_statistical else "statistical"
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if performance_statistical else "incomplete",
        "claim_level": claim_level,
        "repeats": {
            "required": repeats,
            "observed": {
                arm_id: (arms.get(arm_id) or {}).get("repeats", 0)
                for arm_id in REQUIRED_PERFORMANCE_ARMS
            },
        },
        "baseline_completeness": {
            "required": list(REQUIRED_PERFORMANCE_ARMS),
            "missing": missing,
            "oracle": "native_resident",
        },
        "mechanism_claim": (
            "confirmed" if mechanism_confirmed else "incomplete"
        ),
        "performance_claim": (
            "statistical" if performance_statistical else "skeleton"
        ),
        "validation": validation,
        "arms": arms,
        "http": _http_summary(http),
        "fairness": {
            "status": (fairness or {}).get("status", "missing"),
            "claim_level": (fairness or {}).get("claim_level"),
        },
        "figures": _figure_data(arms, http, fairness, checkpoint),
        "review_gate": {
            "baseline_completeness": max(0, 5 - len(missing)),
            "falsifiable_design": 5
            if len(manifest.get("rotation") or {}) >= repeats
            else 0,
            "analysis_depth": 5 if performance_statistical else 2,
            "note": "三个维度均需 >=4 才达到论文级；未满足时不得宣称结论。",
        },
        "limitations": [
            "本报告只汇总已有 artifact，不补造缺失数据。",
            "artifact 与清单的 checkpoint/sha/重复次数/轮转/预算/中位数会交叉校验；"
            "任一错误即降级为 skeleton。",
            "native_resident 仅是数值 oracle，不与同预算臂做性能排序。",
            "没有 3 次重复、强基线或在线 HTTP 证据时只能标记 skeleton。",
        ],
    }
    _write_json(output / "u7-report.json", report)
    return report


def _parse_multipliers(text):
    values = tuple(float(item) for item in str(text).split(",") if item.strip())
    if not values or any(value <= 0 for value in values):
        raise ValueError("budget multipliers must be positive")
    return values


def _manifest_command(args):
    manifest = build_manifest(
        args.checkpoint,
        args.output_dir,
        repeats=args.repeats,
        http_rounds=args.http_rounds,
        url=args.url,
        layer_count=args.layer_count,
        atol=args.atol,
        budget_multipliers=_parse_multipliers(args.budget_multipliers),
    )
    run_matrix(manifest, dry_run=True)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "claim_level": manifest["claim_level"],
                "arms": [arm["id"] for arm in manifest["arms"]],
                "rotation": manifest["rotation"],
                "manifest": manifest["deliverables"]["manifest"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(target):
        target.add_argument("--checkpoint", required=True, type=Path)
        target.add_argument("--output-dir", required=True, type=Path)
        target.add_argument("--repeats", type=int, default=REQUIRED_REPEATS)
        target.add_argument("--http-rounds", type=int, default=DEFAULT_HTTP_ROUNDS)
        target.add_argument("--url", default=DEFAULT_URL)
        target.add_argument("--layer-count", type=int, default=2)
        target.add_argument("--atol", type=float, default=0.0)
        target.add_argument("--budget-multipliers", default="0.5,1,1.5")

    manifest_parser = sub.add_parser("manifest", help="写入清单并以 dry-run 输出命令")
    common(manifest_parser)
    manifest_parser.set_defaults(func=_manifest_command)

    run_parser = sub.add_parser("run", help="按清单执行实验；--dry-run 只写命令")
    common(run_parser)
    run_parser.add_argument("--dry-run", action="store_true")

    def _run_command(args):
        manifest = build_manifest(
            args.checkpoint,
            args.output_dir,
            repeats=args.repeats,
            http_rounds=args.http_rounds,
            url=args.url,
            layer_count=args.layer_count,
            atol=args.atol,
            budget_multipliers=_parse_multipliers(args.budget_multipliers),
        )
        result = run_matrix(manifest, dry_run=args.dry_run)
        if not args.dry_run:
            result["report"] = build_report(args.output_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    run_parser.set_defaults(func=_run_command)

    report_parser = sub.add_parser("report", help="汇总已有 artifact 并判定 skeleton")
    report_parser.add_argument("--output-dir", required=True, type=Path)

    def _report_command(args):
        report = build_report(args.output_dir)
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "claim_level": report["claim_level"],
                    "mechanism_claim": report["mechanism_claim"],
                    "performance_claim": report["performance_claim"],
                    "missing": report["baseline_completeness"]["missing"],
                    "report": str(args.output_dir / "u7-report.json"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )

    report_parser.set_defaults(func=_report_command)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
