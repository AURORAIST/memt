"""R4 CPU integration: MemT Head Pages through GMMR live VABP.

The kernel is replaced with a deterministic NumPy operation. This verifies
Layer-scoped coordinate binding, live residency selection, two-slot staging
and candidate rollback without pretending to validate CUDA/Triton kernels.
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

try:
    import memt_stack.matrix_memory as gmmr
except ModuleNotFoundError as error:
    if error.name != "memt_stack.matrix_memory":
        raise
    gmmr = None

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
from memt_stack.inference.runtime.matrix.matrix_memory_backend import GMMRMemoryStatePool
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from memt_stack.inference.runtime.state.paged import PagedStatePool


@unittest.skipIf(gmmr is None, "GMMR optional dependency not installed")
class GMMRVABPTests(unittest.TestCase):
    def setUp(self):
        self.runtime = gmmr.Runtime.open(device="cpu", budget=gmmr.ResourceBudget(device_bytes=512))
        self.addCleanup(self.runtime.close)
        descriptors = tuple(
            MatrixDescriptor(f"layer.{layer}.head.{index}", (2, 2), (2, 2))
            for layer in range(2)
            for index in range(2)
        )
        self.contract = MemoryContract(
            descriptors, CompatibilityDescriptor("MemT-test", "fp32", "head-page")
        )
        self.backend = GMMRMemoryStatePool(
            self.runtime,
            self.contract,
            {
                0: tuple(item.matrix_id for item in descriptors[:2]),
                1: tuple(item.matrix_id for item in descriptors[2:]),
            },
            page_bytes=16,
        )
        self.addCleanup(self.drop_all)
        self.regions = tuple(item.region for item in descriptors)
        self.backend.create("source")
        self.backend.create("candidate")
        for layer in (0, 1):
            values = torch.arange(layer * 8, (layer + 1) * 8, dtype=torch.float32)
            self.backend.write("source", layer, values.view(1, 2, 2, 2))
        self.backend.set_version("source", 1)
        self.backend.set_version("candidate", 0)

    def drop_all(self):
        for object_id in self.backend.object_ids:
            self.backend.drop(object_id)
        self.backend.collect()

    def _warm_layer0_tail(self, snapshot):
        handle = self.backend._slot("source").handle
        with handle.lease_device_page((1,), snapshot=snapshot, owner="r4-test-warm"):
            pass

    def _run(self, *, fail_at=None, retain=False, adoption_observation=None):
        order = []
        self.runtime.retain_backed_outputs = retain
        manager = self.runtime.device_residency
        layer0_regions = self.regions[:2]
        with self.backend.step(
            AccessPlan(self.regions, layer0_regions), request_id="r4-vabp-cpu"
        ) as step:
            step.add_reader("source")
            # This is a partial-slot update: the backend copies the untouched
            # Layer 1 pages into the same candidate transaction before staging.
            step.add_writer("source", "candidate", UpdatePlan(layer0_regions))
            writer = step.bindings(("source",), ("candidate",)).writers[0]
            self._warm_layer0_tail(step._readers["source"].snapshot)

            def prepare(index, scratch_scope=None):
                order.append(index)
                return index

            def read(index, state, scratch_scope=None):
                return None

            def launch(operands, source, output):
                if operands == fail_at:
                    raise RuntimeError(f"injected Head failure: {operands}")
                np.add(source, 1, out=output)

            with patch(
                "memt_stack.inference.models.common.matrix_memory_head_scan.launch_prepared_head",
                side_effect=launch,
            ):
                report = writer.write_native_heads(
                    self.backend.groups[0],
                    prepare,
                    read,
                    live_schedule=True,
                    ready_window=2,
                    launch_fn=launch,
                )
                # stage_update's public SPI returns PipelineAdmission after
                # draining; the former live-planner report is no longer returned.
                self.assertEqual(report.tile_count, 2)
                self.assertEqual(report.depth, 2)
                if adoption_observation is not None:
                    adoption_observation["retained_before_commit"] = (
                        manager.stats().retained_candidate_count
                    )
                    adoption_observation["uploads_before_commit"] = manager.stats().upload_count
                    transaction_id = step._writer.transaction.transaction_id
                    adoption_observation["allocations"] = {
                        key.coordinate: (
                            record.buffer.allocation_id,
                            record.buffer.generation,
                        )
                        for key, record in manager._backed_candidates.items()
                        if key.transaction_id == transaction_id
                    }
                step.commit()
                if adoption_observation is not None:
                    stats = manager.stats()
                    adoption_observation["adopted_after_commit"] = stats.adopted_candidate_count
                    adoption_observation["uploads_after_commit"] = stats.upload_count
                    adoption_observation["retained_after_commit"] = stats.retained_candidate_count
                    for coordinate, identity in adoption_observation["allocations"].items():
                        with self.backend._slot("candidate").handle.lease_device_page(
                            coordinate
                        ) as lease:
                            self.assertEqual(
                                (lease.allocation_id, lease.allocation_generation),
                                identity,
                            )
            self.backend.set_version("candidate", 2)
        return order, report

    def _read_all(self, object_id):
        with self.backend._snapshot(object_id) as snapshot:
            return torch.stack(
                [self.backend._read(object_id, snapshot, region) for region in self.regions]
            ).unsqueeze(0)

    def test_protected_native_layers_share_one_completion_envelope(self):
        self.runtime.retain_backed_outputs = False
        expected = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2) + 1
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer("source", "candidate", UpdatePlan(self.regions))
            writer = step.bindings(("source",), ("candidate",)).writers[0]
            writer.reserve_native_update()
            envelope = writer.transaction._completion
            for layer in (0, 1):
                report = writer.write_native_heads(
                    self.backend.groups[layer],
                    lambda index: index,
                    lambda index, state: None,
                    launch_fn=lambda operands, source, output: np.add(source, 1, out=output),
                )
                self.assertEqual(report.depth, 1)
                self.assertIs(writer.transaction._completion, envelope)
                self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)
            step.commit()
            self.backend.set_version("candidate", 2)
        torch.testing.assert_close(self._read_all("candidate"), expected, rtol=0, atol=0)
        self.assertEqual(self.runtime.disk_store.reserved_payload_bytes, 0)

    def test_protected_native_second_layer_failure_rolls_back(self):
        self.runtime.retain_backed_outputs = False
        with self.assertRaisesRegex(RuntimeError, "protected failure"):
            with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
                step.add_writer("source", "candidate", UpdatePlan(self.regions))
                writer = step.bindings(("source",), ("candidate",)).writers[0]
                writer.reserve_native_update()

                def launch(operands, source, output):
                    if operands == 2:
                        raise RuntimeError("protected failure")
                    np.add(source, 1, out=output)

                for layer in (0, 1):
                    writer.write_native_heads(
                        self.backend.groups[layer],
                        lambda index: layer * 2 + index,
                        lambda index, state: None,
                        launch_fn=launch,
                    )
                step.commit()
        torch.testing.assert_close(self._read_all("candidate"), torch.zeros((1, 4, 2, 2)))
        self.assertEqual(self.runtime.disk_store.reserved_payload_bytes, 0)
        self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)

    def test_native_layer_grant_tracks_actual_window(self):
        from memt_stack.inference.runtime.matrix.native_window_authority import (
            NativeWindowAuthority,
            native_scope,
        )
        from memt_stack.inference.runtime.state_coordination import (
            CostProfile,
            Operation,
            Owner,
            StateCoordinator,
        )
        from memt_stack.inference.runtime.tenancy import TenantQuota

        c = StateCoordinator(
            {"hbm": 512},
            [TenantQuota("a", (("hbm", 512),))],
            CostProfile("native", (1,) * 8),
            quantum=128,
            max_cost=1024,
        )
        self.runtime.retain_backed_outputs = False
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer("source", "candidate", UpdatePlan(self.regions))
            writer = step.bindings(("source",), ("candidate",)).writers[0]
            writer.reserve_native_update()
            tx = writer.transaction
            for layer in (0, 1):
                owner = Owner(
                    "a", "session", "inc", tx.transaction_id, "worker", "native", "state", "request"
                )
                op = Operation(
                    owner,
                    str(layer),
                    step._readers["source"].snapshot.manifest_id,
                    native_scope(((2 * layer,), (2 * layer + 1,))),
                    (8, 0, 0, 64, 0, 32, 0, 0),
                    layer,
                )
                self.assertEqual(c.choose((op,)), op)
                auth = NativeWindowAuthority(c, op, revalidate=lambda op: True)

                def launch(operands, source, output):
                    self.assertEqual(c.snapshot()["state"], "started")
                    self.assertEqual(
                        c.physical.snapshot()["pools"]["hbm"]["active"],
                        self.runtime.device_pool.stats().allocated_bytes,
                    )
                    np.add(source, 1, out=output)

                writer.write_native_heads(
                    self.backend.groups[layer],
                    lambda index: index,
                    lambda index, state: None,
                    launch_fn=launch,
                    authority=auth,
                )
                self.assertEqual(auth.receipt.work, op.upper)
                self.assertEqual(c.snapshot()["state"], "idle")
                self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)
            step.commit()
            self.backend.set_version("candidate", 2)
        torch.testing.assert_close(
            self._read_all("candidate"),
            torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2) + 1,
            rtol=0,
            atol=0,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires a real CUDA device")
    def test_native_layer_grant_real_cuda(self):
        from memt_stack.inference.runtime.matrix.native_window_authority import (
            NativeWindowAuthority,
            native_scope,
        )
        from memt_stack.inference.runtime.state_coordination import (
            CostProfile,
            Operation,
            Owner,
            StateCoordinator,
        )
        from memt_stack.inference.runtime.tenancy import TenantQuota

        with gmmr.Runtime.open(
            device="cuda:0", budget=gmmr.ResourceBudget(device_bytes=4096)
        ) as rt:
            rt.retain_backed_outputs = False
            backend = GMMRMemoryStatePool(rt, self.contract, self.backend.groups, page_bytes=16)
            backend.create("source")
            backend.create("candidate")
            backend.set_version("source", 0)
            backend.set_version("candidate", 0)
            c = StateCoordinator(
                {"hbm": 4096},
                [TenantQuota("a", (("hbm", 4096),))],
                CostProfile("cuda-native", (1,) * 8),
                quantum=128,
                max_cost=1024,
            )
            stream = torch.cuda.Stream(device=0)
            with backend.step(AccessPlan(self.regions, self.regions)) as step:
                step.add_writer("source", "candidate", UpdatePlan(self.regions))
                writer = step.bindings(("source",), ("candidate",)).writers[0]
                writer.reserve_native_update()
                for layer in (0, 1):
                    owner = Owner(
                        "a",
                        "session",
                        "inc",
                        writer.transaction.transaction_id,
                        "worker",
                        "native",
                        "state",
                        "request",
                    )
                    op = Operation(
                        owner,
                        str(layer),
                        step._readers["source"].snapshot.manifest_id,
                        native_scope(((2 * layer,), (2 * layer + 1,))),
                        (8, 32, 32, 0, 0, 32, 0, 0),
                        layer,
                    )
                    self.assertEqual(c.choose((op,)), op)
                    auth = NativeWindowAuthority(c, op, revalidate=lambda op: True)

                    def launch(operands, source, output):
                        self.assertTrue(source.is_cuda)
                        self.assertEqual(c.snapshot()["state"], "started")
                        self.assertEqual(
                            c.physical.snapshot()["pools"]["hbm"]["active"],
                            rt.device_pool.stats().allocated_bytes,
                        )
                        torch.add(source, 2, out=output)

                    writer.write_native_heads(
                        backend.groups[layer],
                        lambda index: index,
                        lambda index, state: None,
                        launch_fn=launch,
                        authority=auth,
                        stream=stream,
                    )
                    self.assertEqual(auth.receipt.work, op.upper)
                    self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
                step.commit()
                backend.set_version("candidate", 1)
            with backend._snapshot("candidate") as snapshot:
                for region in self.regions:
                    torch.testing.assert_close(
                        backend._read("candidate", snapshot, region),
                        torch.full((2, 2), 2.0),
                    )
            backend.drop("source")
            backend.drop("candidate")
            backend.collect()

    def test_live_vabp_selects_warm_head_and_never_dispatches_other_layer(self):
        order, report = self._run()
        self.assertEqual(order, [1, 0])
        self.assertEqual(report.tile_count, len(order))
        expected = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
        expected[:, :2] += 1
        torch.testing.assert_close(self._read_all("candidate"), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            self._read_all("source"),
            torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2),
            rtol=0,
            atol=0,
        )

    def test_backed_output_retention_requires_vabp_live_page_execution(self):
        pool = PagedStatePool(
            {0: (1, 1, 2, 2)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cpu",
            external_storage=True,
        )
        with self.assertRaisesRegex(ValueError, "requires VABP live Page execution"):
            MemoryRuntime(
                pool,
                gmmr_native=True,
                gmmr_pipeline=True,
                gmmr_retain_backed_outputs=True,
                matrix_memory_vabp=False,
            )
        # Invalid options fail before attaching a backend or taking a slot.
        self.assertIsNone(pool.matrix_delegate)
        self.assertEqual(pool.free_slots, pool.capacity)

    def test_memt_native_vabp_pipeline_adopts_head_allocations(self):
        observed = {}
        order, report = self._run(retain=True, adoption_observation=observed)
        self.assertEqual(order, [1, 0])
        self.assertEqual(report.depth, 2)
        self.assertEqual(observed["retained_before_commit"], 2)
        self.assertEqual(set(observed["allocations"]), {(0,), (1,)})
        self.assertEqual(observed["adopted_after_commit"], 2)
        self.assertEqual(observed["retained_after_commit"], 0)
        # Commit/adoption must not upload the producer output a second time.
        self.assertEqual(observed["uploads_after_commit"], observed["uploads_before_commit"])
        expected = torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2)
        expected[:, :2] += 1
        torch.testing.assert_close(self._read_all("candidate"), expected, rtol=0, atol=0)

    def test_mid_pipeline_failure_does_not_publish_candidate(self):
        with self.assertRaisesRegex(RuntimeError, "injected Head failure"):
            self._run(fail_at=0)
        # Candidate transaction is poisoned and rolled back. The source and
        # previously published candidate roots remain byte-for-byte unchanged.
        torch.testing.assert_close(
            self._read_all("source"),
            torch.arange(16, dtype=torch.float32).view(1, 4, 2, 2),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            self._read_all("candidate"),
            torch.zeros((1, 4, 2, 2)),
            rtol=0,
            atol=0,
        )
        self.assertEqual(self.runtime.stats().active_snapshot_count, 0)


if __name__ == "__main__":
    unittest.main()
