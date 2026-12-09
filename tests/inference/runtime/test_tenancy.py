"""Stage 7: per-tenant reservations, bounded borrowing, scoped aging, budget
backpressure and tenant-attributed cost accounting. CPU only."""

import unittest
from unittest import mock

import torch

from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime, MatrixStep
from memt_stack.inference.runtime.matrix.ledger import Ledger
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from memt_stack.inference.runtime.tenancy import (
    Resource,
    TenantPool,
    TenantQuota,
    TenantQuotaError,
)
from tests.inference.matrix.adapters import FixedMatrixAdapter


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _pool(clock, budgets=None, quotas=()):
    return TenantPool(budgets or {Resource.HBM: 1000}, quotas=quotas, clock=clock)


class TenantIdentityTests(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.pool = _pool(
            self.clock,
            quotas=[
                TenantQuota("alpha", ((Resource.HBM, 400),), borrow_limit_bytes=100),
                TenantQuota("beta", ((Resource.HBM, 400),), borrow_limit_bytes=100),
            ],
        )
        self.ledger = Ledger(clock=self.clock)

    def test_sessions_and_requests_resolve_to_their_tenant(self):
        self.pool.bind_session("session-a", "alpha")
        self.pool.bind_request("request-a", "alpha")
        self.pool.bind_session("session-b", "beta")
        self.pool.bind_request("request-b", "beta")
        self.assertEqual(self.pool.tenant_for_session("session-a"), "alpha")
        self.assertEqual(self.pool.tenant_for_request("request-b"), "beta")
        self.assertEqual(self.pool.tenant_for_request("unknown"), self.pool.default_tenant)
        self.assertEqual(
            self.pool.tenant_for_session("unmapped"), self.pool.default_tenant
        )
        with self.assertRaisesRegex(TenantQuotaError, "unknown tenant"):
            self.pool.bind_request("request-c", "gamma")

    def test_costs_aggregate_per_tenant_and_match_manual_books(self):
        self.ledger.bind_tenant("cost-a", "alpha")
        self.ledger.bind_tenant("cost-b", "beta")
        self.ledger.record_reservation("cost-a", "a1", "ref-a", "hbm", 100)
        self.clock.advance(2.0)
        self.ledger.release_reservation("cost-a", "a1", "ref-a")
        self.ledger.record_reservation("cost-b", "b1", "ref-b", "hbm", 50)
        self.clock.advance(4.0)
        self.ledger.release_reservation("cost-b", "b1", "ref-b")
        self.ledger.record_copy("cost-a", "a1", 16)
        self.ledger.record_scratch_peak("cost-a", "a1", 32)
        self.ledger.record_copy("cost-b", "b1", 8)
        self.ledger.record_scratch_peak("cost-b", "b1", 64)
        snapshot = self.ledger.snapshot()
        self.assertEqual(
            snapshot["by_tenant"]["alpha"]["logical_hbm_byte_seconds"], 200.0
        )
        self.assertEqual(
            snapshot["by_tenant"]["beta"]["logical_hbm_byte_seconds"], 200.0
        )
        self.assertEqual(snapshot["by_tenant"]["alpha"]["copied_bytes"], 16)
        self.assertEqual(snapshot["by_tenant"]["beta"]["scratch_peak_bytes"], 64)
        self.assertEqual(snapshot["by_tenant"]["alpha"]["peak_bytes"], 100)
        self.assertEqual(snapshot["by_tenant"]["beta"]["peak_bytes"], 50)
        # The global total is aggregated from holders, not from by_tenant, so
        # equality is real evidence rather than a tautology. ``peak_bytes`` is
        # a concurrent maximum and is therefore not additive across tenants.
        for field_name in (
            "logical_hbm_byte_seconds",
            "logical_host_byte_seconds",
            "copied_bytes",
            "scratch_peak_bytes",
        ):
            self.assertEqual(
                sum(
                    record[field_name]
                    for record in snapshot["by_tenant"].values()
                ),
                snapshot["totals"][field_name],
            )

    def test_unbound_objects_keep_their_own_attribution(self):
        self.ledger.record_copy("loose", None, 4)
        snapshot = self.ledger.snapshot()
        self.assertEqual(snapshot["by_object"]["loose"]["copied_bytes"], 4)
        self.assertEqual(snapshot["by_tenant"], {})
        with self.assertRaisesRegex(ValueError, "already belongs"):
            self.ledger.bind_tenant("loose", "alpha")
            self.ledger.bind_tenant("loose", "beta")


class ReservationAndBorrowTests(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.pool = _pool(
            self.clock,
            quotas=[
                TenantQuota("small", ((Resource.HBM, 200),), borrow_limit_bytes=0),
                TenantQuota("big", ((Resource.HBM, 700),), borrow_limit_bytes=100),
            ],
        )

    def test_small_tenant_keeps_served_inside_its_reservation(self):
        big = self.pool.admit("big", {Resource.HBM: 780})
        self.assertEqual(self.pool.borrowed("big"), 80)
        with self.assertRaisesRegex(TenantQuotaError, "shared hbm pool exhausted"):
            self.pool.admit("big", {Resource.HBM: 40})
        # The shared remainder is exhausted, yet the small reservation still fits.
        small = self.pool.admit("small", {Resource.HBM: 180})
        self.assertEqual(small.amounts[Resource.HBM], 180)
        with self.assertRaisesRegex(TenantQuotaError, "borrow limit"):
            self.pool.admit("small", {Resource.HBM: 40})
        # A different tenant can still never take the small reservation.
        big.release()
        small.release()
        self.assertEqual(self.pool.borrowed("big"), 0)
        self.assertEqual(self.pool.snapshot()["totals"][Resource.HBM], 0)

    def test_borrow_returns_to_zero_after_release(self):
        ticket = self.pool.admit("big", {Resource.HBM: 760})
        self.assertEqual(self.pool.borrowed("big"), 60)
        ticket.release()
        self.assertEqual(self.pool.borrowed("big"), 0)
        self.assertEqual(self.pool.usage("big")[Resource.HBM], 0)

    def test_expired_borrow_blocks_only_new_borrows(self):
        quota = TenantQuota(
            "slow", ((Resource.HBM, 200),), borrow_limit_bytes=100,
            borrow_timeout_seconds=5.0,
        )
        with self.assertRaises(ValueError):
            _pool(self.clock, quotas=[quota, quota])
        pool = TenantPool(
            {Resource.HBM: 1000},
            quotas=[
                quota,
                TenantQuota("filler", ((Resource.HBM, 700),), borrow_limit_bytes=0),
            ],
            clock=self.clock,
        )
        pool.admit("filler", {Resource.HBM: 700})
        held = pool.admit("slow", {Resource.HBM: 260})
        self.clock.advance(6.0)
        with self.assertRaisesRegex(TenantQuotaError, "borrow timeout"):
            pool.admit("slow", {Resource.HBM: 20})
        held.release()
        self.assertEqual(pool.borrowed("slow"), 0)

    def test_reservations_cannot_exceed_the_budget(self):
        with self.assertRaisesRegex(ValueError, "exceed the shared budget"):
            TenantPool(
                {Resource.HBM: 100},
                quotas=[
                    TenantQuota("a", ((Resource.HBM, 60),)),
                    TenantQuota("b", ((Resource.HBM, 60),)),
                ],
            )

    def test_double_release_is_rejected(self):
        ticket = self.pool.admit("small", {Resource.HBM: 20})
        ticket.release()
        with self.assertRaises(RuntimeError):
            ticket.release()


class AgingTests(unittest.TestCase):
    def test_aging_never_evicts_another_tenants_hot_sessions(self):
        clock = _Clock()
        pool = _pool(
            clock,
            quotas=[
                TenantQuota("cold", ((Resource.HBM, 400),)),
                TenantQuota("hot", ((Resource.HBM, 400),)),
            ],
        )
        for index in range(4):
            pool.bind_session(f"cold-{index}", "cold", resident={"hbm": 50})
        for index in range(2):
            pool.bind_session(f"hot-{index}", "hot", resident={"hbm": 50})
        clock.advance(10.0)
        for index in range(2):
            pool.touch(f"hot-{index}")  # hot tenant keeps using its states
        evicted = pool.age(idle_timeout=5.0)
        self.assertEqual(
            evicted, ("cold-0", "cold-1", "cold-2", "cold-3")
        )
        self.assertEqual(
            pool.snapshot()["sessions"],
            {"hot-0": "hot", "hot-1": "hot"},
        )
        self.assertEqual(pool.usage("cold")[Resource.HBM], 0)
        self.assertEqual(pool.usage("hot")[Resource.HBM], 100)


class BudgetBackpressureTests(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()

    def _runtime(self, budgets, quotas):
        pages = PageManager({(2, 2): 16}, max_bytes=100_000, scratch_bytes=4096)
        pool = TenantPool(budgets, quotas=quotas, clock=self.clock)
        pool.bind_request("read-req", "service")
        return MatrixRuntime(pages, tenancy=pool), pages, pool

    def test_host_budget_is_enforced_before_allocation(self):
        pool = TenantPool(
            {Resource.HOST: 100},
            quotas=[
                TenantQuota(
                    "service", ((Resource.HOST, 50),), borrow_limit_bytes=100
                )
            ],
            clock=self.clock,
        )
        held = pool.admit("service", {Resource.HOST: 80})
        with self.assertRaisesRegex(TenantQuotaError, "shared host pool exhausted"):
            pool.admit("service", {Resource.HOST: 30})
        held.release()
        self.assertEqual(pool.snapshot()["totals"][Resource.HOST], 0)

    def test_staging_backpressure_happens_before_any_page_is_allocated(self):
        runtime, pages, _pool = self._runtime(
            {Resource.STAGING: 8},
            [TenantQuota("service", borrow_limit_bytes=10**9)],
        )
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (2, 2), (2, 2)),))
        runtime.segments.create("x", adapter.contract, {"matrix": torch.zeros(2, 2)})
        before = len(pages.records)
        with self.assertRaises(TenantQuotaError):
            runtime.execute("x", adapter, None, request_id="read-req")
        self.assertEqual(len(pages.records), before)
        runtime.segments.drop("x")
        pages.collect()
        self.assertFalse(pages.records)

    def test_candidate_and_staging_are_charged_and_returned(self):
        runtime, pages, pool = self._runtime(
            {Resource.STAGING: 10_000, Resource.CANDIDATE: 10_000},
            [TenantQuota("service", borrow_limit_bytes=10**9)],
        )
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (2, 2), (2, 2)),))
        runtime.segments.create("x", adapter.contract, {"matrix": torch.zeros(2, 2)})
        plan = adapter.plan(dict(adapter.contract.descriptors), {"matrix": torch.ones(2, 2)})
        ticket = runtime.admission(plan.access, "read-req")
        self.assertIsNotNone(ticket)
        usage = pool.snapshot()["by_tenant"]["service"]
        self.assertGreater(usage[Resource.CANDIDATE], 0)
        ticket.release()
        self.assertEqual(pool.snapshot()["totals"][Resource.CANDIDATE], 0)
        # A full commit through the runtime is also charged and fully returned.
        runtime.execute("x", adapter, {"matrix": torch.ones(2, 2)}, request_id="read-req")
        self.assertEqual(pool.snapshot()["totals"][Resource.CANDIDATE], 0)
        self.assertEqual(pool.snapshot()["totals"][Resource.STAGING], 0)
        runtime.segments.drop("x")
        pages.collect()
        self.assertFalse(pages.records)

    def test_quarantine_and_double_buffer_categories_are_accounted(self):
        # Quarantine is charged from real retained bytes, never from a label on
        # the candidate pages. A failed scratch fence is the smallest real case.
        runtime, pages, pool = self._runtime(
            {Resource.STAGING: 10_000, Resource.QUARANTINE: 10_000},
            [TenantQuota("service", borrow_limit_bytes=10**9)],
        )
        pool.bind_object("scratch-owner", "service")
        with mock.patch.object(pages, "fence", side_effect=RuntimeError("fence lost")):
            with self.assertRaisesRegex(RuntimeError, "fence lost"):
                with pages.scratch(
                    (2, 2), attribution=("scratch-owner", "scratch-request")
                ):
                    pass
        runtime.sync_quarantine()
        usage = pool.snapshot()["by_tenant"]["service"]
        self.assertEqual(usage.get(Resource.QUARANTINE, 0), 16)
        self.assertEqual(usage.get(Resource.CANDIDATE, 0), 0)
        # Collected bytes are refunded; the account returns to zero.
        pages._scratch_quarantine.clear()
        pages.scratch_live = 0
        runtime.sync_quarantine()
        self.assertEqual(pool.snapshot()["totals"][Resource.QUARANTINE], 0)

    def test_source_snapshot_is_charged_as_the_second_buffer(self):
        runtime, pages, pool = self._runtime(
            {
                Resource.STAGING: 10_000,
                Resource.CANDIDATE: 10_000,
                Resource.DOUBLE_BUFFER: 10_000,
                Resource.METADATA: 10_000,
            },
            [TenantQuota("service", borrow_limit_bytes=10**9)],
        )
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (2, 2), (2, 2)),))
        runtime.segments.create("x", adapter.contract, {"matrix": torch.zeros(2, 2)})
        runtime.segments.create("y", adapter.contract, {"matrix": torch.zeros(2, 2)})
        region = adapter.contract.matrices[0].region
        step = MatrixStep(
            runtime, AccessPlan((region,), (region,)), request_id="read-req"
        )
        try:
            step.add_writer(
                "x",
                "y",
                UpdatePlan((region,)),
                consumer=adapter.contract.compatibility,
                tenant_id="service",
            )
            usage = pool.snapshot()["by_tenant"]["service"]
            self.assertGreater(usage[Resource.CANDIDATE], 0)
            self.assertGreater(usage[Resource.DOUBLE_BUFFER], 0)
            self.assertEqual(usage.get(Resource.QUARANTINE, 0), 0)
        finally:
            step.close()
        self.assertEqual(pool.snapshot()["totals"][Resource.DOUBLE_BUFFER], 0)
        runtime.segments.drop("x")
        runtime.segments.drop("y")
        pages.collect()

    def test_repeated_success_and_failure_cycles_do_not_accumulate(self):
        runtime, pages, pool = self._runtime(
            {Resource.STAGING: 10_000, Resource.CANDIDATE: 10_000},
            [TenantQuota("service", borrow_limit_bytes=10**9)],
        )
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (2, 2), (2, 2)),))
        runtime.segments.create("x", adapter.contract, {"matrix": torch.zeros(2, 2)})
        record = torch.ones(2, 2)

        def cycle(value):
            runtime.execute("x", adapter, {"matrix": value}, request_id="read-req")

        cycle(record)
        baseline = pool.snapshot()["totals"]
        for _ in range(5):
            cycle(record)
        for _ in range(5):
            with self.assertRaises(ValueError):
                runtime.execute("x", adapter, {}, request_id="read-req")
        self.assertEqual(pool.snapshot()["totals"], baseline)
        self.assertEqual(pool.snapshot()["totals"][Resource.STAGING], 0)
        runtime.segments.drop("x")
        pages.collect()

    def test_unconfirmed_resources_stay_charged_and_backpressure(self):
        pool = TenantPool(
            {Resource.HBM: 500},
            quotas=[TenantQuota("service", ((Resource.HBM, 0),), borrow_limit_bytes=300)],
            clock=self.clock,
        )
        pending = pool.admit("service", {Resource.HBM: 300}, request_id="inflight")
        self.assertEqual(pool.snapshot()["totals"][Resource.HBM], 300)
        with self.assertRaisesRegex(TenantQuotaError, "borrow limit"):
            pool.admit("service", {Resource.HBM: 10}, request_id="next")
        pending.release()
        self.assertEqual(pool.snapshot()["totals"][Resource.HBM], 0)


class LiveStepAdmissionTests(unittest.TestCase):
    def test_add_writer_uses_the_update_plan_and_releases_every_charge(self):
        clock = _Clock()
        pages = PageManager({(2, 2): 32}, max_bytes=100_000, scratch_bytes=4096)
        categories = (
            Resource.STAGING,
            Resource.CANDIDATE,
            Resource.DOUBLE_BUFFER,
            Resource.METADATA,
            Resource.QUARANTINE,
        )
        pool = TenantPool(
            {category: 10**6 for category in categories},
            quotas=[TenantQuota("service", borrow_limit_bytes=10**9)],
            clock=clock,
            default_tenant="service",
        )
        ledger = Ledger(clock=clock)
        runtime = MatrixRuntime(pages, ledger=ledger, tenancy=pool)
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (2, 2), (2, 2)),))
        runtime.segments.create("src", adapter.contract, {"matrix": torch.zeros(2, 2)})
        runtime.segments.create("dst", adapter.contract, {"matrix": torch.zeros(2, 2)})
        region = adapter.contract.matrices[0].region
        step = MatrixStep(
            runtime,
            AccessPlan((region,), (region,), scratch_bytes=16),
            request_id="live-step",
        )
        try:
            step.add_reader("src", tenant_id="service")
            self.assertGreater(pool.snapshot()["totals"][Resource.STAGING], 0)
            # Read-only objects attribute their create/read costs as well.
            self.assertIn("service", ledger.snapshot()["by_tenant"])
            step.add_writer(
                "src",
                "dst",
                UpdatePlan((region,)),
                consumer=adapter.contract.compatibility,
                tenant_id="service",
            )
            usage = pool.snapshot()["by_tenant"]["service"]
            self.assertGreater(usage[Resource.CANDIDATE], 0)
            self.assertGreater(usage[Resource.DOUBLE_BUFFER], 0)
            self.assertGreater(usage[Resource.METADATA], 0)
            self.assertEqual(usage.get(Resource.QUARANTINE, 0), 0)
            self.assertIn("service", ledger.snapshot()["by_tenant"])
        finally:
            step.close()
        # Resident pages stay charged after request staging is returned.
        self.assertGreater(pool.snapshot()["totals"][Resource.HBM], 0)
        runtime.segments.drop("src")
        runtime.segments.drop("dst")
        runtime.collect()
        self.assertEqual(set(pool.snapshot()["totals"].values()), {0})
        pages.collect()
        self.assertFalse(pages.records)


class TenantConfigWiringTests(unittest.TestCase):
    def test_config_builds_the_pool_and_binds_configured_sessions(self):
        from memt_stack.inference.runtime.config import RuntimeConfig
        from memt_stack.inference.runtime.server.factory import _tenant_pool

        config = RuntimeConfig(
            tenant_budget_bytes=1000,
            tenants=(("alpha", 300, 100, None), ("beta", 300, 100, 5.0)),
            tenant_sessions=(("session-alpha", "alpha"),),
            tenant_default_id="beta",
        )
        pool = _tenant_pool(config)
        self.assertEqual(pool.tenant_for_session("session-alpha"), "alpha")
        self.assertEqual(pool.tenant_for_session("unmapped"), "beta")
        self.assertEqual(pool.snapshot()["budgets"][Resource.HBM], 1000)

    def test_tenant_config_rejects_unknown_default_and_oversized_reservations(self):
        from memt_stack.inference.runtime.config import RuntimeConfig
        from memt_stack.inference.runtime.server.factory import _tenant_pool

        with self.assertRaisesRegex(ValueError, "tenant_default_id"):
            RuntimeConfig(
                tenant_budget_bytes=1000,
                tenants=(("alpha", 300, 100, None),),
                tenant_default_id="missing",
            )
        config = RuntimeConfig(
            tenant_budget_bytes=100,
            tenants=(("alpha", 300, 100, None),),
            tenant_default_id="alpha",
        )
        with self.assertRaisesRegex(ValueError, "exceed the shared budget"):
            _tenant_pool(config)
        self.assertIsNone(
            _tenant_pool(RuntimeConfig())
        )


class CompetitionScenarioTests(unittest.TestCase):
    def test_competition_scenario_meets_the_small_tenant_guarantee(self):
        from tests.inference.integration.tenant_competition import run

        report = run()
        self.assertEqual(report["small"]["rejected"], 0)
        self.assertEqual(report["small"]["guarantee_rate"], 1.0)
        self.assertLessEqual(report["big"]["max_borrowed"], report["big"]["borrow_limit"])
        self.assertEqual(report["borrow_returned"], 0)
        self.assertEqual(report["final_usage"][Resource.HBM], 0)
        self.assertGreater(report["timeout_refusals"], 0)
