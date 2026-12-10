"""CPU control-path smoke test for the U6.7 tenant experiment."""

from tools.experiments.tenant_fairness_experiment import run_experiment


def test_u67_borrow_revoke_and_reclaim_experiment_cpu():
    report = run_experiment(device="cpu")
    assert report["status"] == "completed"
    assert report["baseline"]["cross_tenant_read_denied_without_lease"] is True
    assert report["borrowed"]["borrowed_read_succeeded"] is True
    assert report["borrowed"]["borrower_page_ownership_changed"] is False
    assert report["borrowed"]["borrowed_report"]["jain_demand_satisfaction"] == 1.0
    assert report["owner_reclaim"]["reclaimed_bytes"] == report["page_bytes"]
    assert report["physical_after_reclaim"]["device_pool_allocated_bytes"] == report["page_bytes"]
    assert report["correctness"]["exact_generation_retirement"] is True
