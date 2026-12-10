"""Focused compute-scope ownership and admission on the CPU backend."""

import unittest
from unittest.mock import patch

from memt_stack.matrix_memory import ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded, RuntimeCloseError
from memt_stack.matrix_memory.execution.compute_scope import (
    DeviceComputeScope,
    ExternalCudaEnvelope,
    ScratchLifetime,
    ScratchSpec,
    _add_cleanup_note,
)


class ComputeScopeTests(unittest.TestCase):
    def test_scratch_uses_same_pool_and_blocks_runtime_close(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            spec = ScratchSpec("read", "float32", (4,))
            with DeviceComputeScope(rt, (spec,), page_working_bytes=32) as scope:
                self.assertEqual(scope.admission.scratch_bytes, 16)
                self.assertEqual(scope.admission.scratch_aligned_upper_bytes, 19)
                self.assertEqual(scope.admission.managed_working_upper_bytes, 51)
                self.assertEqual(rt.device_pool.stats().allocated_bytes, 16)
                scope.view("read").fill(7)
                with self.assertRaises(RuntimeCloseError):
                    rt.close()
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_alignment_upper_bound_at_admission_boundary(self):
        spec = ScratchSpec("read", "float32", (4,))
        # 16 payload + 3 possible alignment padding + 32 page working bytes.
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=50)) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                with DeviceComputeScope(rt, (spec,), page_working_bytes=32):
                    self.fail("Alignment upper bound must be charged")
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=51)) as rt:
            with DeviceComputeScope(rt, (spec,), page_working_bytes=32) as scope:
                self.assertEqual(scope.admission.managed_working_upper_bytes, 51)
                self.assertEqual(rt.device_pool.stats().allocated_bytes, 16)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_joint_admission_before_allocation(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                with DeviceComputeScope(
                    rt, (ScratchSpec("read", "float32", (9,)),), page_working_bytes=32
                ):
                    self.fail("Over-budget scope")
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_exception_frees_scope(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            with self.assertRaisesRegex(ValueError, "injected"):
                with DeviceComputeScope(
                    rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=32
                ):
                    raise ValueError("injected")
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_scope_constructor_rejects_invalid_arguments(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            for value in (-1, 1.5, True):
                with self.subTest(page_working_bytes=value):
                    with self.assertRaises(ValueError):
                        DeviceComputeScope(rt, (), page_working_bytes=value)
            with self.assertRaises(TypeError):
                DeviceComputeScope(rt, (), page_working_bytes=0, external=object())
            with self.assertRaises(TypeError):
                DeviceComputeScope(rt, (object(),), page_working_bytes=0)
            spec = ScratchSpec("read", "float32", (4,))
            with self.assertRaisesRegex(ValueError, "Duplicate scratch name"):
                DeviceComputeScope(rt, (spec, spec), page_working_bytes=0)

    def test_external_cuda_envelope_rejects_invalid_bounds(self):
        invalid = (
            (0, 0),
            (-1, 0),
            (1, -1),
            (1, 2),
            (True, 0),
            (1, False),
            (1.0, 0),
        )
        for reserved_limit, incremental in invalid:
            with self.subTest(reserved_limit=reserved_limit, incremental=incremental):
                with self.assertRaises(ValueError):
                    ExternalCudaEnvelope(reserved_limit, incremental)
        self.assertEqual(ExternalCudaEnvelope(1024, 512).incremental_bytes, 512)

    def test_scope_requires_budgeted_device_pool(self):
        rt = Runtime()
        try:
            scope = DeviceComputeScope(rt, (), page_working_bytes=0)
            with self.assertRaisesRegex(ValueError, "budgeted DevicePool"):
                scope.open()
            self.assertIsNone(rt._compute_scope)
        finally:
            rt.close()

    def test_cpu_backend_rejects_cuda_only_inputs(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            envelope = ExternalCudaEnvelope(1024, 0)
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                DeviceComputeScope(rt, (), page_working_bytes=0, external=envelope).open()
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                DeviceComputeScope(rt, (), page_working_bytes=0, stream=object()).open()
            with self.assertRaisesRegex(ValueError, "BF16 scratch"):
                DeviceComputeScope(
                    rt, (ScratchSpec("bf16", "bfloat16", (4,)),), page_working_bytes=0
                ).open()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_scope_enforces_single_active_scope_and_single_use(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            first = DeviceComputeScope(
                rt, (ScratchSpec("first", "float32", (4,)),), page_working_bytes=0
            )
            second = DeviceComputeScope(
                rt, (ScratchSpec("second", "float32", (4,)),), page_working_bytes=0
            )
            first.open()
            with self.assertRaisesRegex(RuntimeError, "single-use compute scope"):
                second.open()
            first.close()
            first.close()
            with self.assertRaisesRegex(RuntimeError, "single-use compute scope"):
                first.open()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_invalid_lifetime_plan_fails_before_scope_registration(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            scope = DeviceComputeScope(
                rt,
                (ScratchSpec("read", "float32", (4,)),),
                page_working_bytes=0,
                lifetimes=(ScratchLifetime("other", 0, 1),),
            )
            with self.assertRaisesRegex(ValueError, "Exactly one lifetime"):
                scope.open()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_advance_and_view_require_active_lifetime_scope(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            scope.open()
            with self.assertRaisesRegex(RuntimeError, "No active scratch lifetime plan"):
                scope.advance(0)
            scope.close()
            with self.assertRaisesRegex(RuntimeError, "not active"):
                scope.view("read")
            with self.assertRaisesRegex(RuntimeError, "No active scratch lifetime plan"):
                scope.advance(0)
            scope.close()

    def test_partial_allocation_failure_releases_prior_workspace(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            original = rt.device_residency.allocate_workspace_buffer
            calls = 0

            def fail_second_allocation(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected second allocation failure")
                return original(*args, **kwargs)

            scope = DeviceComputeScope(
                rt,
                (
                    ScratchSpec("read", "float32", (4,)),
                    ScratchSpec("write", "float32", (4,)),
                ),
                page_working_bytes=0,
            )
            with patch.object(
                rt.device_residency,
                "allocate_workspace_buffer",
                side_effect=fail_second_allocation,
            ):
                with self.assertRaisesRegex(RuntimeError, "second allocation"):
                    scope.open()
            self.assertEqual(calls, 2)
            self.assertFalse(scope._active)
            self.assertEqual(scope._owners, [])
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_open_cleanup_failure_preserves_primary_error_and_allows_retry(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            original_close = scope.close
            with (
                patch.object(
                    rt.device_residency,
                    "allocate_workspace_buffer",
                    side_effect=RuntimeError("injected allocation failure"),
                ),
                patch.object(scope, "close", side_effect=RuntimeError("injected cleanup failure")),
            ):
                with self.assertRaisesRegex(RuntimeError, "allocation failure") as caught:
                    scope.open()
            self.assertTrue(
                any(
                    "cleanup remains owned" in note
                    for note in getattr(caught.exception, "__notes__", ())
                )
            )
            self.assertTrue(scope._active)
            original_close()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_close_detects_still_owned_allocation_and_can_retry(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            scope.open()
            with patch.object(rt.device_pool, "has_allocation", return_value=True):
                with self.assertRaisesRegex(RuntimeError, "still owned"):
                    scope.close()
            self.assertTrue(scope._active)
            self.assertEqual(len(scope._owners), 1)
            self.assertTrue(scope._owners[0][0].closed)
            scope.close()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_close_rejects_owner_mismatch_and_can_retry(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            scope.open()
            rt._compute_scope = object()
            with self.assertRaisesRegex(RuntimeError, "ownership mismatch"):
                scope.close()
            self.assertTrue(scope._active)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
            rt._compute_scope = scope
            scope.close()
            self.assertIsNone(rt._compute_scope)

    def test_context_exit_closes_scope_when_external_check_fails(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            scope.open()
            with patch.object(
                scope,
                "check_external",
                side_effect=ResourceBudgetExceeded("injected external boundary failure"),
            ):
                with self.assertRaisesRegex(ResourceBudgetExceeded, "external boundary"):
                    scope.__exit__(None, None, None)
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_context_exit_preserves_body_error_when_cleanup_fails(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            scope.open()
            body_error = ValueError("original body failure")
            with patch.object(scope, "close", side_effect=RuntimeError("injected cleanup failure")):
                self.assertFalse(scope.__exit__(ValueError, body_error, None))
            self.assertTrue(
                any(
                    "cleanup remains owned" in note for note in getattr(body_error, "__notes__", ())
                )
            )
            scope.close()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_context_exit_preserves_external_error_when_cleanup_fails(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            scope = DeviceComputeScope(
                rt, (ScratchSpec("read", "float32", (4,)),), page_working_bytes=0
            )
            scope.open()
            original_close = scope.close
            with (
                patch.object(
                    scope,
                    "check_external",
                    side_effect=ResourceBudgetExceeded("injected external check failure"),
                ),
                patch.object(scope, "close", side_effect=RuntimeError("injected cleanup failure")),
            ):
                with self.assertRaisesRegex(
                    ResourceBudgetExceeded, "external check failure"
                ) as caught:
                    scope.__exit__(None, None, None)
            self.assertTrue(
                any(
                    "cleanup remains owned" in note
                    for note in getattr(caught.exception, "__notes__", ())
                )
            )
            original_close()
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_cleanup_note_fallback_without_base_exception_add_note(self):
        class LegacyError(Exception):
            add_note = None

        error = LegacyError("legacy runtime")
        _add_cleanup_note(error, "cleanup context")
        self.assertEqual(error.__notes__, ["cleanup context"])


if __name__ == "__main__":
    unittest.main()
