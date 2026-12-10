"""Tests for fixed-budget HBM pressure sweeps."""

import json

from tools.experiments.hbm_pressure import run_hbm_pressure_sweep


def test_hbm_pressure_sweep_holds_pool_fixed_and_reports_eviction(tmp_path):
    report = run_hbm_pressure_sweep(
        tmp_path / "pressure",
        pool_bytes=512,
        page_side=8,
        ratios=(1.0, 3.0),
        rounds=2,
        seed=19,
        device="cpu",
    )

    assert report["status"] == "completed"
    assert report["measurement_kind"] == "cpu_bytearray_correctness_smoke"
    assert report["configuration"]["pool_bytes_effective"] == 512
    assert len(report["points"]) == 2

    resident, pressured = report["points"]
    assert resident["hbm_pool_bytes"] == pressured["hbm_pool_bytes"] == 512
    assert resident["working_set_pages"] == 2
    assert pressured["working_set_pages"] == 6
    assert resident["achieved_working_set_to_hbm_ratio"] == 1.0
    assert pressured["achieved_working_set_to_hbm_ratio"] == 3.0
    assert resident["status"] == pressured["status"] == "passed"
    assert resident["correct_accesses"] == resident["access_count"]
    assert pressured["correct_accesses"] == pressured["access_count"]
    assert pressured["eviction_count"] > 0
    assert pressured["cache_miss_count"] > resident["cache_miss_count"]
    assert 0 < pressured["peak_hbm_utilization"] <= 1.0
    assert pressured["cache_hit_rate"] is not None
    assert pressured["transfer_bytes_by_tier"]["h2d"] > 0
    assert resident["accounting_ok"] is pressured["accounting_ok"] is True

    saved = json.loads(
        (tmp_path / "pressure" / "hbm_pressure_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved["status"] == "completed"
    assert len(saved["points"]) == 2
    assert (tmp_path / "pressure" / "hbm_pressure_summary.csv").is_file()
    assert (
        tmp_path / "pressure" / "working-set-6-pages" / "gmmr-managed"
        / "resource_events.jsonl"
    ).is_file()


def test_hbm_pressure_sweep_rejects_pool_smaller_than_one_page(tmp_path):
    try:
        run_hbm_pressure_sweep(
            tmp_path / "too-small",
            pool_bytes=128,
            page_side=8,
            ratios=(1.0,),
        )
    except ValueError as exc:
        assert "at least one page" in str(exc)
    else:
        raise AssertionError("expected a too-small HBM pool to be rejected")


def test_hbm_pressure_sweep_rejects_invalid_ratios(tmp_path):
    for ratios in ((0.0,), (-1.0,), (1.0, 1.0)):
        try:
            run_hbm_pressure_sweep(
                tmp_path / "invalid",
                pool_bytes=512,
                page_side=8,
                ratios=ratios,
            )
        except ValueError:
            continue
        raise AssertionError(f"expected invalid ratios to be rejected: {ratios}")
