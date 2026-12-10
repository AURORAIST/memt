"""Runtime counters, Prometheus export and pre-allocation capacity planning."""

import unittest

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.metrics import RuntimeMetrics, render_prometheus
from memt_stack.inference.runtime.state.capacity import (
    format_report,
    plan_capacity,
)
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_fixtures import execution_pool as pool


class MetricsTests(unittest.TestCase):
    def test_counters_histograms_and_labels(self):
        metrics = RuntimeMetrics()
        metrics.increment("memt_publish_total")
        metrics.increment("memt_publish_total")
        metrics.increment("memt_admission_total", writes=1)
        metrics.observe_ms("memt_publish_milliseconds", 0.75)
        metrics.observe_ms("memt_publish_milliseconds", 40.0)
        snapshot = metrics.snapshot({"memt_sessions": 2})
        self.assertEqual(snapshot["counters"]["memt_publish_total"], 2)
        self.assertEqual(snapshot["counters"]['memt_admission_total{writes="1"}'], 1)
        histogram = snapshot["histograms"]["memt_publish_milliseconds"]
        self.assertEqual(histogram["count"], 2)
        self.assertEqual(histogram["buckets"]["0.5"], 0)
        self.assertEqual(histogram["buckets"]["1.0"], 1)
        self.assertEqual(histogram["buckets"]["1000.0"], 2)
        self.assertAlmostEqual(histogram["sum_ms"], 40.75)
        self.assertEqual(snapshot["gauges"]["memt_sessions"], 2)

    def test_prometheus_export_keeps_labels_and_rank(self):
        metrics = RuntimeMetrics()
        metrics.increment("memt_admission_total", writes=1)
        metrics.observe_ms("memt_publish_milliseconds", 1.0)
        text = render_prometheus(metrics.snapshot({"memt_sessions": 1, "custom": 3}), rank=1)
        self.assertIn('memt_admission_total{rank="1",writes="1"} 1', text)
        self.assertIn('memt_publish_milliseconds_bucket{le="0.05",rank="1"} 0', text)
        self.assertIn('memt_publish_milliseconds_bucket{le="+Inf",rank="1"} 1', text)
        self.assertIn('memt_publish_milliseconds_sum{rank="1"} 1.0', text)
        self.assertIn('memt_sessions{rank="1"} 1', text)
        self.assertIn('memt_custom{rank="1"} 3', text)

    def test_runtime_reports_live_gauges_and_counters(self):
        import torch

        runtime = MemoryRuntime(pool())
        sessions = runtime.worker_sessions
        sessions.create("a")
        sessions.begin("a", "t")
        rid = "memt|a|commit:1|c"
        sessions.prepare(rid, "t")
        runtime.begin(batch([rid]))
        hidden, output = torch.ones(2, 2), torch.empty(2, 2)
        for layer in runtime.pool.storage:
            runtime.run_layer(layer, hidden, output, Compute())
        runtime.finish(True)
        sessions.fence("a")
        sessions.publish("a", "t")
        snapshot = runtime.metrics_snapshot()
        self.assertEqual(snapshot["counters"]['memt_session_created_total{cloned="0"}'], 1)
        self.assertEqual(snapshot["counters"]["memt_transaction_begun_total"], 1)
        self.assertEqual(snapshot["counters"]["memt_commit_prepared_total"], 1)
        self.assertEqual(snapshot["counters"]["memt_publish_total"], 1)
        self.assertEqual(snapshot["histograms"]["memt_publish_milliseconds"]["count"], 1)
        self.assertEqual(snapshot["gauges"]["memt_sessions"], 1)
        self.assertEqual(snapshot["gauges"]["memt_open_transactions"], 0)
        self.assertGreater(snapshot["gauges"]["memt_states"], 0)
        sessions.reset("a", close=True)
        self.assertEqual(runtime.metrics_snapshot()["counters"]["memt_session_closed_total"], 1)

    def test_u6_ready_scheduler_fairness_gauges_are_exported(self):
        from types import SimpleNamespace

        from memt_stack.inference.runtime.server.fairness import TenantReadyScheduler

        runtime = MemoryRuntime(pool())
        ready = TenantReadyScheduler()
        waiting = SimpleNamespace(rid="memt|b|query|1")
        running = SimpleNamespace(rid="memt|a|query|2")
        owners = {waiting.rid: "b", running.rid: "a"}
        ready.observe([waiting], lambda req: owners[req.rid], running=[running])
        ready.mark_scheduled("a")
        ready.mark_deferred("b")
        runtime._tenant_ready_scheduler = ready

        gauges = runtime.metrics_snapshot()["gauges"]
        self.assertEqual(gauges['memt_ready_deferred_total{tenant="b"}'], 1)
        self.assertEqual(gauges["memt_ready_deferred_total"], 1)
        self.assertEqual(gauges["memt_fair_peak_competing_tenants"], 2)
        self.assertEqual(gauges["memt_ready_peak_waiting_tenants"], 1)
        self.assertLessEqual(gauges["memt_ready_normalized_service_gap"], 1.0)

    def test_runtime_counts_aborts(self):
        runtime = MemoryRuntime(pool())
        sessions = runtime.worker_sessions
        sessions.create("a")
        sessions.begin("a", "t")
        sessions.abort("a", "t")
        snapshot = runtime.metrics_snapshot()
        self.assertEqual(snapshot["counters"]["memt_abort_total"], 1)
        self.assertEqual(snapshot["gauges"]["memt_open_transactions"], 0)


class CapacityTests(unittest.TestCase):
    def test_cli_paged_geometry_and_gpu_only_bytes_are_exact(self):
        import contextlib
        import importlib.util
        import io
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parents[3] / "memt/inference/tools" / "capacity_report.py"
        spec = importlib.util.spec_from_file_location("capacity_report_paged", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = module.main(
                [
                    "--layers",
                    "2",
                    "--heads",
                    "2",
                    "--dim",
                    "8",
                    "--sessions",
                    "1",
                    "--commits",
                    "1",
                    "--state-layout",
                    "paged",
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["pages_per_session"], 4)
        self.assertEqual(report["gpu_bytes"], 3 * 4 * (256 + 8))
        self.assertEqual(report["staging_bytes"], 0)

    def test_plan_counts_sessions_plus_commits(self):
        report = plan_capacity(
            {2: (1, 2, 4, 4)},
            sessions=4,
            inflight_commits=2,
            host_slots=6,
            staging_bytes=1 << 20,
        )
        self.assertEqual(report.state_bytes_per_session, 32 * 4)
        self.assertEqual((report.gpu_slots, report.gpu_bytes), (6, 8 * 2 * (256 + 8)))
        self.assertEqual((report.host_slots, report.host_bytes), (6, 6 * 128))
        self.assertTrue(report.problems() == [])
        report.require()

    def test_budget_overflow_is_actionable(self):
        report = plan_capacity(
            {2: (1, 2, 4, 4)},
            sessions=4,
            inflight_commits=2,
            gpu_budget_bytes=100,
            host_budget_bytes=100,
            host_slots=1,
        )
        problems = report.problems()
        self.assertEqual(len(problems), 2)
        with self.assertRaises(CapacityError):
            report.require()
        self.assertIn("GPU state pool needs", format_report(report) + " ".join(problems))

    def test_host_staging_counts_against_the_host_budget(self):
        report = plan_capacity(
            {2: (1, 2, 4, 4)},
            sessions=1,
            inflight_commits=1,
            host_slots=1,
            staging_bytes=100,
            host_budget_bytes=1 * 128 + 100,
        )
        self.assertEqual(report.problems(), [])
        tighter = plan_capacity(
            {2: (1, 2, 4, 4)},
            sessions=1,
            inflight_commits=1,
            host_slots=1,
            staging_bytes=100,
            host_budget_bytes=1 * 128 + 99,
        )
        self.assertEqual(len(tighter.problems()), 1)

    def test_host_plan_uses_declared_physical_gpu_slots(self):
        report = plan_capacity(
            {2: (1, 2, 4, 4)},
            sessions=1000,
            inflight_commits=1,
            gpu_slots=2,
            host_slots=1001,
            gpu_budget_bytes=3 * 2 * (256 + 8),
        )
        report.require()
        self.assertEqual(report.gpu_bytes, 3 * 2 * (256 + 8))
        self.assertEqual(report.gpu_slots, 2)

    def test_report_states_where_gpu_slots_came_from(self):
        derived = plan_capacity({2: (1, 2, 4, 4)}, sessions=4, inflight_commits=2)
        self.assertIn("6 slots (4 materialized states + 2 commits)", format_report(derived))
        self.assertIn("logical sessions: 4", format_report(derived))
        lean = plan_capacity({2: (1, 2, 4, 4)}, sessions=1000, inflight_commits=2, materialized=4)
        self.assertEqual(lean.gpu_slots, 6)
        self.assertIn("logical sessions: 1000", format_report(lean))
        declared = plan_capacity({2: (1, 2, 4, 4)}, sessions=4, inflight_commits=2, gpu_slots=2)
        self.assertIn("2 slots (declared physical)", format_report(declared))

    def test_empty_sessions_do_not_size_the_pools(self):
        report = plan_capacity({2: (1, 2, 4, 4)}, sessions=1000, materialized=8, inflight_commits=2)
        self.assertEqual((report.gpu_slots, report.gpu_bytes), (10, 12 * 2 * (256 + 8)))
        with self.assertRaises(ValueError):
            plan_capacity({2: (1, 2, 4, 4)}, sessions=4, materialized=5, inflight_commits=1)

    def test_cli_plans_by_materialized_states(self):
        import contextlib
        import importlib.util
        import io
        from pathlib import Path

        path = Path(__file__).resolve().parents[3] / "memt/inference/tools" / "capacity_report.py"
        spec = importlib.util.spec_from_file_location("capacity_report_cli", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = module.main(["--sessions", "8", "--host-slots", "10"])
        self.assertEqual(code, 1)
        self.assertIn("explicit --gpu-slots", stderr.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = module.main(["--sessions", "8", "--materialized", "0"])
        self.assertEqual(code, 1)
        self.assertIn("between 1 and --sessions", stderr.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = module.main(["--sessions", "1000", "--materialized", "64", "--commits", "2"])
        self.assertEqual(code, 0)
        self.assertIn("66 slots (64 materialized states + 2 commits)", stdout.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = module.main(
                [
                    "--sessions",
                    "8",
                    "--commits",
                    "2",
                    "--host-slots",
                    "4",
                    "--gpu-slots",
                    "3",
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("must cover 8 materialized states + 2", stderr.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = module.main(
                [
                    "--sessions",
                    "1000",
                    "--materialized",
                    "64",
                    "--commits",
                    "2",
                    "--host-slots",
                    "66",
                    "--gpu-slots",
                    "3",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("3 slots (declared physical)", stdout.getvalue())

    def test_factory_preserves_physical_capacity_and_isolates_rank_backing(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import torch

        from memt_stack.inference.runtime.config import RuntimeConfig
        from memt_stack.inference.runtime.server.factory import create_state_runtime

        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Host/GPU runtime allocation")
        with tempfile.TemporaryDirectory() as directory:
            cfg = RuntimeConfig(
                max_sessions_per_rank=3,
                max_inflight_commits_per_rank=1,
                gpu_state_slots=2,
                host_state_capacity=4,
                host_state_max_bytes=128 << 20,
                host_state_reserve_bytes=0,
                host_state_backing=directory,
            )
            with (
                patch("atexit.register"),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_rank", return_value=1),
                patch(
                    "memt_stack.inference.runtime.server.factory._device_budget",
                    return_value=3 * 2 * (256 + 8),
                ),
            ):
                runtime = create_state_runtime({2: (1, 2, 4, 4)}, cfg, "cuda")
            self.assertEqual(runtime.pool.capacity, 2)
            self.assertEqual(
                Path(runtime.host_pool.config.backing_path), Path(directory) / "rank-1"
            )
            runtime.close()


class HostConfigTests(unittest.TestCase):
    def test_default_staging_fits_the_budget(self):
        config = HostPoolConfig(2, 1 << 20)
        self.assertEqual(config.staging_bytes, min(64 << 20, 1 << 20))


if __name__ == "__main__":
    unittest.main()
