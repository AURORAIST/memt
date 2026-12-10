"""Non-joint single-transaction page-graph deep queue integration test.

Unlike the checkpoint arms, this test drives one protected native writer
directly, so it can opt into the deep queue without the fault-injection probe
that requires a per-launch call. A captured graph intentionally replays the
scan without calling the launcher, so injection cannot observe it there.
"""
import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

try:
    import memt_stack.matrix_memory as gmmr
except ModuleNotFoundError as error:
    if error.name != "memt_stack.matrix_memory":
        raise
    gmmr = None

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
from memt_stack.inference.runtime.matrix.matrix_memory_backend import GMMRMemoryStatePool
from memt_stack.inference.runtime.matrix.native_window_authority import (
    NativeWindowAuthority,
    native_scope,
)
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from memt_stack.inference.runtime.matrix.residency_authority import ResidencyAuthority
from memt_stack.inference.runtime.state_coordination import (
    CostProfile,
    Operation,
    Owner,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger

DEEP_ENV = {
    "MEMT_PAGE_GRAPH": "1",
    "MEMT_PAGE_GRAPH_TRANSPORT": "1",
    "MEMT_PAGE_GRAPH_BATCH": "1",
    "MEMT_PAGE_GRAPH_WINDOWS": "4",
}

CROSS_ENV = dict(DEEP_ENV, MEMT_PAGE_GRAPH_CROSS_LANE="1")


class _Dispatch:
    """Minimal NativeDispatch surface used by the non-joint deep branch."""

    def __init__(self, coordinator, runtime, residency, *, session="1"):
        self.coordinator = coordinator
        self.residency = residency
        self.pipeline_depth = 2
        self.retain_output = False
        self.session = session

    def group_operation(self, writer, plan, coordinates, sequence):
        step = writer.step
        reader = step._readers[step._source]
        rt = step.pool.runtime
        tenant = step.pool._slot(step._source).tenant_id
        cuda = rt.device_pool.device.startswith("cuda")
        counts = [0] * 8
        for coordinate in coordinates:
            tile = plan.tile(coordinate)
            inputs = sum(page.byte_length for page in tile.input_pages)
            output = tile.output_bytes
            work = (tile.output.size, inputs if cuda else 0, output if cuda else 0,
                    0 if cuda else inputs + output, 0, output, 0, 0)
            for i, n in enumerate(work):
                counts[i] += n
        owner = Owner(
            tenant, self.session, "1", writer.transaction.transaction_id,
            rt.runtime_id, "native-update", "state", "request",
        )
        return Operation(
            owner, f"request:group:{sequence}", reader.snapshot.manifest_id,
            native_scope(coordinates), tuple(counts), sequence,
        )

    def close(self):
        pass

    def group_authority(self, operation, group):
        return NativeWindowAuthority(
            self.coordinator, operation, group=group,
            revalidate=lambda candidate: candidate == operation,
            residency=self.residency, pipeline_depth=self.pipeline_depth,
            retain_output=self.retain_output,
        )


@unittest.skipIf(gmmr is None, "GMMR optional dependency not installed")
class NonJointPageGraphTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        self.rt = gmmr.Runtime.open(
            device="cuda:0",
            budget=gmmr.ResourceBudget(
                device_bytes=1 << 20, host_payload_bytes=1 << 16,
                pinned_bytes=0, storage_bytes=1 << 20,
            ),
        )
        self.addCleanup(self.rt.close)
        caps = {
            "hbm": 1 << 20,
            "host": self.rt.page_store.cache.capacity_bytes,
            "ssd": 1 << 20,
        }
        self.coordinator = StateCoordinator(
            caps, [TenantQuota("a", tuple(caps.items()))],
            CostProfile("native", (1,) * 8), quantum=4096, max_cost=4096,
            pinned_bytes=0,
        )
        self.rt.configure_backing_tenants(
            {"a": {"host": caps["host"], "ssd": caps["ssd"]}},
            authority=self.coordinator.physical,
        )
        self.residency = ResidencyAuthority(self.rt, self.coordinator)
        self.rt.device_residency.configure_residency_authority(self.residency)

        descriptors = tuple(
            MatrixDescriptor(f"head.{index}", (2, 2), (2, 2)) for index in range(4)
        )
        contract = MemoryContract(
            descriptors, CompatibilityDescriptor("MemT-test", "fp32", "head-page")
        )
        self.backend = GMMRMemoryStatePool(
            self.rt, contract, {0: tuple(d.matrix_id for d in descriptors)},
            page_bytes=16,
        )
        self.addCleanup(self.drop_all)
        self.regions = tuple(d.region for d in descriptors)
        self.backend.create("source", tenant_id="a")
        self.backend.create("candidate", tenant_id="a")
        values = torch.arange(16, dtype=torch.float32)
        self.backend.write("source", 0, values.view(1, 4, 2, 2))
        self.backend.set_version("source", 1)
        self.backend.set_version("candidate", 0)

    def drop_all(self):
        for object_id in self.backend.object_ids:
            self.backend.drop(object_id)
        self.backend.collect()
        self.residency.flush()
        self.assertEqual(self.rt.device_pool.stats().allocated_bytes, 0)

    def _read_all(self, object_id):
        with self.backend._snapshot(object_id) as snapshot:
            return torch.stack(
                [self.backend._read(object_id, snapshot, region)
                 for region in self.regions]
            ).unsqueeze(0)

    def test_execute_native_forward_builds_arena_and_deep_batch(self):
        """Full single-sample forward: arena creation + deep batch + ef 0.0."""
        from types import SimpleNamespace

        from memt_stack.inference.models.common import (
            matrix_memory_forward,
            matrix_memory_head_scan,
        )
        from memt_stack.inference.models.common.matrix_memory_forward import (
            execute_native_forward,
        )
        from memt_stack.inference.models.qwen.layer import QwenMemoryBlock

        def fake_launch(prepared, source, destination):
            torch.add(source, 1, out=destination)

        device = torch.device(self.rt.device_pool.device)
        hidden = torch.zeros((4, 4), dtype=torch.bfloat16, device=device)
        block = object.__new__(QwenMemoryBlock)
        object.__setattr__(block, "hidden_size", 4)
        object.__setattr__(block, "value_dim", 4)
        head_cols = 1
        adapter = SimpleNamespace(
            contract=self.backend.contract, block=block,
            _tiled_enabled=False, _head_cols=head_cols,
        )

        seen = {}

        def fake_prepare(adapter, hidden, commit, lengths, *, arena=None, **kwargs):
            seen["arena"] = arena
            rows = len(hidden)

            def read(index, state, tile_scope=None):
                return state.reshape(1, rows, 1, 1)

            def prepared(index, tile_scope=None):
                return index

            def finish(reads):
                return reads[0, :, :, 0].contiguous()

            return read, prepared, finish, hidden.dtype

        env = dict(DEEP_ENV)
        env["MEMT_PAGE_GRAPH_NONJOINT"] = "1"
        env["MEMT_EXPERIMENT_COMMIT_PLAN_CACHE"] = "1"
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer(
                "source", "candidate", UpdatePlan(self.regions), tenant_id="a"
            )
            writer = step.bindings(("source",), ("candidate",)).writers[0]
            writer.reserve_native_update()
            step.native_dispatch = _Dispatch(
                self.coordinator, self.rt, self.residency
            )
            reader = step._readers["source"]
            bindings = SimpleNamespace(
                reference_only=True, readers=(reader,),
                writers=(writer,), step=step,
            )
            request = SimpleNamespace(
                hidden=hidden, lengths=(len(hidden),), projection=None, commit=True,
            )
            with patch.dict(os.environ, env), patch.object(
                matrix_memory_forward, "_prepare_qwen", fake_prepare
            ), patch.object(
                matrix_memory_head_scan, "launch_prepared_head", fake_launch
            ):
                residual, _ = execute_native_forward(adapter, bindings, request)
            self.assertEqual(residual.shape, (4, 4))
            self.assertEqual(residual.dtype, torch.bfloat16)
            self.assertIsNotNone(seen.get("arena"))
            self.assertEqual(step.last_page_report.pages, (4,))
            self.assertGreater(step.last_page_report.depth, 2)
            self.assertGreaterEqual(step.last_page_report.graph_captures, 1)
            step.commit()
            self.backend.set_version("candidate", 2)

        expected = torch.arange(
            16, dtype=torch.bfloat16, device=device
        ).view(4, 4).t().contiguous()
        torch.testing.assert_close(residual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            self._read_all("candidate"),
            torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2) + 1,
            rtol=0, atol=0,
        )

    def test_single_transaction_uses_deep_page_graph(self):
        device = torch.device(self.rt.device_pool.device)
        arena = self.rt.page_graph_arena.slot(
            lane="source", family="test", device=device,
            rows=2, cols=2, tokens=1, heads=4, head_cols=2, fused=False,
        )
        dispatch = _Dispatch(self.coordinator, self.rt, self.residency)

        expected = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2) + 1
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer(
                "source", "candidate", UpdatePlan(self.regions), tenant_id="a"
            )
            writer = step.bindings(("source",), ("candidate",)).writers[0]
            writer.reserve_native_update()
            step.native_dispatch = dispatch
            with patch.dict(os.environ, DEEP_ENV):
                report = writer.write_native_heads(
                    self.backend.groups[0],
                    lambda index: index,
                    lambda index, source: None,
                    launch_fn=lambda operands, source, output: torch.add(
                        source, 1, out=output
                    ),
                    arena=arena,
                )
            # 4 窗口 > 2，整层 4 页由一次多流 replay 提交。
            self.assertEqual(report.pages, (4,))
            self.assertGreater(report.depth, 2)
            self.assertGreaterEqual(report.graph_captures, 1)
            self.assertGreaterEqual(report.graph_replays, 1)
            step.commit()
            self.backend.set_version("candidate", 2)
        with self.backend._snapshot("candidate") as snapshot:
            candidate = torch.stack(
                [self.backend._read("candidate", snapshot, region)
                 for region in self.regions]
            ).unsqueeze(0)
        torch.testing.assert_close(candidate, expected, rtol=0, atol=0)
        with self.backend._snapshot("source") as snapshot:
            source = torch.stack(
                [self.backend._read("source", snapshot, region)
                 for region in self.regions]
            ).unsqueeze(0)
        torch.testing.assert_close(
            source, torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2),
            rtol=0, atol=0,
        )

    def _create_second_pair(self):
        """第二组 source/candidate，让两条 lane 有独立事务与对象。"""
        values = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2) + 100
        self.backend.create("source2", tenant_id="a")
        self.backend.create("candidate2", tenant_id="a")
        self.backend.write("source2", 0, values)
        self.backend.set_version("source2", 1)
        self.backend.set_version("candidate2", 0)
        return values

    def _stage_pair(self, *, second_geometry, env):
        """两条 lane 走同一个 GrantGroup，返回组报告。"""
        from memt_stack.inference.runtime.matrix.matrix_memory_native_step import (
            build_native_group_admission,
        )
        from memt_stack.inference.runtime.matrix.native_group_executor import (
            NativeGroupUpdate,
            stage_native_group,
        )

        device = torch.device(self.rt.device_pool.device)
        self._create_second_pair()
        descriptors = self.backend.contract.matrices
        heads = tuple(self.backend._heads[item.matrix_id] for item in descriptors)
        page_shape = self.backend.descriptor.page_shape[0]
        stages = []
        with ExitStack() as stack:
            pairs = (
                ("source", "candidate", (2, 2)),
                ("source2", "candidate2", second_geometry),
            )
            for sequence, (source, target, geometry) in enumerate(pairs):
                step = stack.enter_context(
                    self.backend.step(AccessPlan(self.regions, self.regions))
                )
                step.add_writer(source, target, UpdatePlan(self.regions), tenant_id="a")
                writer = step.bindings((source,), (target,)).writers[0]
                writer.reserve_native_update()
                # 组内第二条 lane 需要独立的 session，协调器才会一并选中。
                dispatch = _Dispatch(
                    self.coordinator, self.rt, self.residency,
                    session=f"session-{sequence}",
                )
                step.native_dispatch = dispatch
                reader = step._readers[source]
                arena = self.rt.page_graph_arena.slot(
                    lane=reader.object_id, family="test", device=device,
                    rows=geometry[0], cols=geometry[1], tokens=1,
                    heads=len(heads), head_cols=geometry[1], fused=False,
                )

                def page_launch(src, dst):
                    torch.add(src, 1, out=dst)

                graph_pages = {
                    (head.start // page_shape,): (index, page_launch)
                    for index, head in enumerate(heads)
                }

                def kernel(inputs, out, workspace, tile, stream, transition,
                           graph_pages=graph_pages):
                    _, launch = graph_pages[tile.coordinate]
                    launch(inputs.pages[0].reshape(out.shape), out)

                kernel.graph_pages = graph_pages
                coordinates = tuple(graph_pages)
                plan, admission = build_native_group_admission(writer, coordinates)
                operation = dispatch.group_operation(writer, plan, coordinates, sequence)
                stages.append(
                    (operation, step, writer, admission, kernel, arena,
                     reader.snapshot, dispatch)
                )
            group = self.coordinator.choose_group(tuple(item[0] for item in stages))
            self.assertIsNotNone(group)
            self.assertEqual(len(group.operations), 2)
            by_operation = {item[0]: item for item in stages}
            updates = tuple(
                NativeGroupUpdate(
                    by_operation[operation][7].group_authority(operation, group),
                    by_operation[operation][2].transaction,
                    by_operation[operation][3],
                    by_operation[operation][4],
                    source_snapshot=by_operation[operation][6],
                    arena=by_operation[operation][5],
                )
                for operation in group.operations
            )
            with patch.dict(os.environ, env):
                report = stage_native_group(group, updates, schedule="fifo",
                                            ready_window=8)
            for _, step, writer, _, _, _, _, _ in stages:
                writer.written.extend(self.regions)
                step.commit()
            self.backend.set_version("candidate", 2)
            self.backend.set_version("candidate2", 2)
        return report

    def test_two_lanes_share_one_cross_lane_replay(self):
        """同一几何的双 lane 由一次 replay 合批，数值保持一致。"""
        ledger = ResourceCostLedger(run_id="cross-lane")
        self.rt.attach_resource_ledger(ledger)
        report = self._stage_pair(second_geometry=(2, 2), env=CROSS_ENV)
        self.assertEqual(report.pages, (4, 4))
        self.assertTrue(report.cross_lane)
        self.assertGreaterEqual(report.graph_captures, 1)
        self.assertGreaterEqual(report.graph_replays, 2)
        batches = [
            event.metadata for event in ledger.events()
            if event.status == "submitted"
            and event.metadata.get("operation") == "batch_page_graph"
        ]
        self.assertTrue(any(item.get("lanes") == 2 for item in batches))
        self.assertTrue(any(len(item.get("lane_set", ())) == 2 for item in batches))
        base = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
        torch.testing.assert_close(self._read_all("candidate"), base + 1, rtol=0, atol=0)
        torch.testing.assert_close(self._read_all("candidate2"), base + 101, rtol=0, atol=0)

    def test_cross_lane_switch_off_keeps_per_lane_batches(self):
        """关闭跨 lane 仍然逐 lane 合批，数值不变。"""
        ledger = ResourceCostLedger(run_id="cross-lane-off")
        self.rt.attach_resource_ledger(ledger)
        report = self._stage_pair(second_geometry=(2, 2), env=DEEP_ENV)
        self.assertEqual(report.pages, (4, 4))
        self.assertFalse(report.cross_lane)
        batches = [
            event.metadata for event in ledger.events()
            if event.status == "submitted"
            and event.metadata.get("operation") == "batch_page_graph"
        ]
        self.assertTrue(batches)
        self.assertTrue(all(item.get("lanes") == 1 for item in batches))
        base = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
        torch.testing.assert_close(self._read_all("candidate"), base + 1, rtol=0, atol=0)
        torch.testing.assert_close(self._read_all("candidate2"), base + 101, rtol=0, atol=0)

    def test_cross_lane_geometry_mismatch_falls_back(self):
        """几何不一致时退回逐 lane 提交并留下可归因原因。"""
        ledger = ResourceCostLedger(run_id="cross-lane-mismatch")
        self.rt.attach_resource_ledger(ledger)
        report = self._stage_pair(second_geometry=(1, 4), env=CROSS_ENV)
        self.assertEqual(report.pages, (4, 4))
        self.assertFalse(report.cross_lane)
        reasons = [
            event.metadata.get("reason")
            for event in ledger.events()
            if event.status == "fallback"
            and event.metadata.get("phase") == "page_graph_cross_lane_fallback"
        ]
        self.assertIn("lane geometry mismatch", reasons)
        base = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
        torch.testing.assert_close(self._read_all("candidate"), base + 1, rtol=0, atol=0)
        torch.testing.assert_close(self._read_all("candidate2"), base + 101, rtol=0, atol=0)
