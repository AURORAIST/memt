"""Coverage for ScratchSpec, ScratchLifetime, ScratchLifetimePlan,
ExternalCudaEnvelope, and DeviceComputeScope CPU paths.

CUDA-only paths (ExternalCudaEnvelope, BF16, stream checks) are skipped
when no CUDA device is available.
"""
import unittest

import numpy as np

from memt_stack.matrix_memory import ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.execution.compute_scope import (
    ComputeAdmission,
    DeviceComputeScope,
    ExternalCudaEnvelope,
    ScratchLifetime,
    ScratchLifetimePlan,
    ScratchPlacement,
    ScratchSpec,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rt(bytes=256):
    return Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=bytes))


def _spec(name="s", dtype="float32", shape=(4,)):
    return ScratchSpec(name, dtype, shape)


# ---------------------------------------------------------------------------
# ScratchSpec validation (L24, L26, L28)
# ---------------------------------------------------------------------------

class ScratchSpecTests(unittest.TestCase):
    def test_empty_name_raises(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ScratchSpec("", "float32", (4,))

    def test_non_string_name_raises(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ScratchSpec(None, "float32", (4,))

    def test_empty_shape_raises(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ScratchSpec("s", "float32", ())

    def test_zero_dimension_raises(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ScratchSpec("s", "float32", (0, 4))

    def test_float_dimension_raises(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ScratchSpec("s", "float32", (2.0,))

    def test_bad_dtype_raises(self):
        with self.assertRaisesRegex(ValueError, "primitive numeric dtype"):
            ScratchSpec("s", "object", (4,))

    def test_valid_uint8(self):
        s = ScratchSpec("buf", "uint8", (16,))
        self.assertEqual(s.nbytes, 16)
        self.assertEqual(s.itemsize, 1)

    def test_valid_float64(self):
        s = ScratchSpec("buf", "float64", (3, 4))
        self.assertEqual(s.nbytes, 3 * 4 * 8)

    def test_bfloat16_itemsize(self):
        # bfloat16 is not a numpy dtype; itemsize is hardcoded to 2.
        s = ScratchSpec("buf", "bfloat16", (8,))
        self.assertEqual(s.itemsize, 2)
        self.assertEqual(s.nbytes, 16)
        self.assertEqual(s.alignment, 2)


# ---------------------------------------------------------------------------
# ScratchLifetime validation (L56)
# ---------------------------------------------------------------------------

class ScratchLifetimeTests(unittest.TestCase):
    def test_empty_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid scratch lifetime"):
            ScratchLifetime("", 0, 1)

    def test_first_greater_than_last_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid scratch lifetime"):
            ScratchLifetime("s", 3, 1)

    def test_negative_first_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid scratch lifetime"):
            ScratchLifetime("s", -1, 0)

    def test_float_phase_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid scratch lifetime"):
            ScratchLifetime("s", 0, 1.0)

    def test_equal_first_last_valid(self):
        lt = ScratchLifetime("s", 2, 2)
        self.assertEqual(lt.first, lt.last)


# ---------------------------------------------------------------------------
# ScratchLifetimePlan.build validation (L81, L83, L85)
# ---------------------------------------------------------------------------

class ScratchLifetimePlanBuildTests(unittest.TestCase):
    def _specs_and_lifetimes(self):
        specs = (ScratchSpec("a", "float32", (4,)), ScratchSpec("b", "float32", (4,)))
        lifetimes = (ScratchLifetime("a", 0, 0), ScratchLifetime("b", 1, 1))
        return specs, lifetimes

    def test_non_power_of_two_alignment_raises(self):
        specs, lifetimes = self._specs_and_lifetimes()
        with self.assertRaisesRegex(ValueError, "power of two"):
            ScratchLifetimePlan.build(specs, lifetimes, alignment=3)

    def test_zero_alignment_raises(self):
        specs, lifetimes = self._specs_and_lifetimes()
        with self.assertRaisesRegex(ValueError, "power of two"):
            ScratchLifetimePlan.build(specs, lifetimes, alignment=0)

    def test_non_integer_alignment_raises(self):
        specs, lifetimes = self._specs_and_lifetimes()
        with self.assertRaisesRegex(ValueError, "power of two"):
            ScratchLifetimePlan.build(specs, lifetimes, alignment=4.0)

    def test_non_scratch_spec_raises(self):
        _, lifetimes = self._specs_and_lifetimes()
        with self.assertRaisesRegex(TypeError, "ScratchSpec"):
            ScratchLifetimePlan.build(("not-a-spec", "also-bad"), lifetimes, alignment=4)

    def test_non_scratch_lifetime_raises(self):
        specs, _ = self._specs_and_lifetimes()
        with self.assertRaisesRegex(TypeError, "ScratchLifetime"):
            ScratchLifetimePlan.build(specs, ("bad", "also-bad"), alignment=4)

    def test_mismatched_names_raises(self):
        specs = (ScratchSpec("a", "float32", (4,)),)
        lifetimes = (ScratchLifetime("b", 0, 0),)
        with self.assertRaisesRegex(ValueError, "Exactly one lifetime"):
            ScratchLifetimePlan.build(specs, lifetimes, alignment=4)

    def test_duplicate_spec_name_raises(self):
        specs = (ScratchSpec("a", "float32", (4,)), ScratchSpec("a", "float32", (4,)))
        lifetimes = (ScratchLifetime("a", 0, 0),)
        with self.assertRaisesRegex(ValueError, "Exactly one lifetime"):
            ScratchLifetimePlan.build(specs, lifetimes, alignment=4)

    def test_duplicate_lifetime_name_raises(self):
        specs = (ScratchSpec("a", "float32", (4,)),)
        lifetimes = (ScratchLifetime("a", 0, 0), ScratchLifetime("a", 1, 1))
        with self.assertRaisesRegex(ValueError, "Exactly one lifetime"):
            ScratchLifetimePlan.build(specs, lifetimes, alignment=4)

    def test_valid_disjoint_reuse(self):
        specs = (ScratchSpec("a", "float32", (4,)), ScratchSpec("b", "float32", (4,)))
        lifetimes = (ScratchLifetime("a", 0, 0), ScratchLifetime("b", 1, 1))
        plan = ScratchLifetimePlan.build(specs, lifetimes, alignment=4)
        places = {p.name: p.offset for p in plan.placements}
        # Disjoint lifetimes: b reuses a's slot.
        self.assertEqual(places["a"], places["b"])

    def test_overlapping_lifetimes_get_distinct_slots(self):
        specs = (ScratchSpec("a", "float32", (4,)), ScratchSpec("b", "float32", (4,)))
        lifetimes = (ScratchLifetime("a", 0, 1), ScratchLifetime("b", 0, 1))
        plan = ScratchLifetimePlan.build(specs, lifetimes, alignment=4)
        places = {p.name: p.offset for p in plan.placements}
        self.assertNotEqual(places["a"], places["b"])

    def test_empty_specs_produces_zero_arena(self):
        plan = ScratchLifetimePlan.build((), (), alignment=4)
        self.assertEqual(plan.arena_bytes, 0)
        self.assertEqual(plan.peak_live_bytes, 0)


# ---------------------------------------------------------------------------
# ExternalCudaEnvelope validation (L141-147)
# ---------------------------------------------------------------------------

class ExternalCudaEnvelopeTests(unittest.TestCase):
    def test_zero_reserved_limit_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid external CUDA envelope"):
            ExternalCudaEnvelope(reserved_limit_bytes=0, incremental_bytes=0)

    def test_negative_incremental_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid external CUDA envelope"):
            ExternalCudaEnvelope(reserved_limit_bytes=1024, incremental_bytes=-1)

    def test_incremental_exceeds_limit_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid external CUDA envelope"):
            ExternalCudaEnvelope(reserved_limit_bytes=100, incremental_bytes=200)

    def test_non_integer_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid external CUDA envelope"):
            ExternalCudaEnvelope(reserved_limit_bytes=1024.0, incremental_bytes=0)

    def test_valid_zero_incremental(self):
        env = ExternalCudaEnvelope(reserved_limit_bytes=1024, incremental_bytes=0)
        self.assertEqual(env.incremental_bytes, 0)

    def test_valid_equal_incremental_and_limit(self):
        env = ExternalCudaEnvelope(reserved_limit_bytes=512, incremental_bytes=512)
        self.assertEqual(env.reserved_limit_bytes, 512)


# ---------------------------------------------------------------------------
# DeviceComputeScope constructor validation (L174, L176, L180, L182)
# ---------------------------------------------------------------------------

class DeviceComputeScopeConstructorTests(unittest.TestCase):
    def test_negative_page_working_bytes_raises(self):
        with _rt() as rt:
            with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                DeviceComputeScope(rt, (), page_working_bytes=-1)

    def test_non_integer_page_working_bytes_raises(self):
        with _rt() as rt:
            with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                DeviceComputeScope(rt, (), page_working_bytes=1.0)

    def test_bad_external_type_raises(self):
        with _rt() as rt:
            with self.assertRaisesRegex(TypeError, "ExternalCudaEnvelope"):
                DeviceComputeScope(rt, (), page_working_bytes=0, external="bad")

    def test_non_scratch_spec_in_specs_raises_on_open(self):
        with _rt() as rt:
            with self.assertRaisesRegex(TypeError, "ScratchSpec"):
                DeviceComputeScope(rt, ("not-a-spec",), page_working_bytes=0)

    def test_duplicate_scratch_name_raises(self):
        with _rt() as rt:
            with self.assertRaisesRegex(ValueError, "Duplicate scratch name"):
                DeviceComputeScope(
                    rt,
                    (ScratchSpec("s", "float32", (4,)), ScratchSpec("s", "float32", (4,))),
                    page_working_bytes=0,
                )


# ---------------------------------------------------------------------------
# DeviceComputeScope open/close behaviour (CPU backend)
# ---------------------------------------------------------------------------

class DeviceComputeScopeOpenTests(unittest.TestCase):
    def test_cpu_envelope_or_stream_raises(self):
        """CUDA envelope and stream are not permitted on the CPU backend."""
        env = ExternalCudaEnvelope(reserved_limit_bytes=1024, incremental_bytes=0)
        with _rt() as rt:
            with self.assertRaisesRegex(ValueError, "CUDA envelope/stream requires CUDA"):
                with DeviceComputeScope(rt, (), page_working_bytes=0, external=env):
                    pass

    def test_cpu_bfloat16_raises(self):
        """BF16 scratch requires the CUDA backend."""
        with _rt(256) as rt:
            with self.assertRaisesRegex(ValueError, "BF16 scratch requires the CUDA backend"):
                with DeviceComputeScope(
                    rt, (ScratchSpec("buf", "bfloat16", (8,)),), page_working_bytes=0
                ):
                    pass

    def test_single_use_enforcement(self):
        """A second open on the same scope object is refused."""
        with _rt() as rt:
            scope = DeviceComputeScope(rt, (_spec(),), page_working_bytes=0)
            with scope:
                with self.assertRaisesRegex(RuntimeError, "single-use"):
                    scope.open()

    def test_concurrent_scopes_refused(self):
        """Two simultaneous scopes on the same Runtime are refused."""
        with _rt(512) as rt:
            with DeviceComputeScope(rt, (_spec(),), page_working_bytes=0):
                with self.assertRaisesRegex(RuntimeError, "single-use"):
                    with DeviceComputeScope(rt, (_spec(),), page_working_bytes=0):
                        pass

    def test_scope_clears_after_exception(self):
        """Scope ownership is released even when the body raises."""
        with _rt() as rt:
            with self.assertRaises(ValueError):
                with DeviceComputeScope(rt, (_spec(),), page_working_bytes=0):
                    raise ValueError("injected")
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_zero_specs_valid(self):
        """A scope with no scratch specs is legal."""
        with _rt() as rt:
            with DeviceComputeScope(rt, (), page_working_bytes=0) as scope:
                self.assertEqual(scope.admission.scratch_bytes, 0)
                self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_pool_capacity_exceeded_raises_before_allocation(self):
        """Admission check fires before any allocation is attempted."""
        with _rt(32) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                with DeviceComputeScope(rt, (_spec("s", "float32", (4,)),),
                                        page_working_bytes=32):
                    pass
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_view_without_lifetime_plan(self):
        """view() without lifetimes returns the pre-built numpy array."""
        with _rt(256) as rt:
            with DeviceComputeScope(rt, (_spec(),), page_working_bytes=0) as scope:
                v = scope.view("s")
                self.assertEqual(v.shape, (4,))
                v.fill(42)
                np.testing.assert_array_equal(scope.view("s"), [42, 42, 42, 42])

    def test_view_inactive_scope_raises(self):
        """view() after the scope exits raises RuntimeError."""
        with _rt(256) as rt:
            with DeviceComputeScope(rt, (_spec(),), page_working_bytes=0) as scope:
                pass
        with self.assertRaisesRegex(RuntimeError, "not active"):
            scope.view("s")

    def test_close_idempotent(self):
        """close() on an already-closed scope is a no-op."""
        with _rt(256) as rt:
            scope = DeviceComputeScope(rt, (_spec(),), page_working_bytes=0)
            with scope:
                pass
            scope.close()  # Must not raise.
            scope.close()  # Second call also safe.


# ---------------------------------------------------------------------------
# advance() and view() with lifetime plan (CPU)
# ---------------------------------------------------------------------------

class ScratchLifetimeScopeTests(unittest.TestCase):
    def _specs_and_lifetimes(self):
        specs = (
            ScratchSpec("a", "float32", (4,)),
            ScratchSpec("b", "float32", (4,)),
        )
        lifetimes = (
            ScratchLifetime("a", 0, 1),
            ScratchLifetime("b", 1, 2),
        )
        return specs, lifetimes

    def test_advance_without_lifetime_plan_raises(self):
        with _rt(256) as rt:
            with DeviceComputeScope(rt, (_spec(),), page_working_bytes=0) as scope:
                with self.assertRaisesRegex(RuntimeError, "No active scratch lifetime plan"):
                    scope.advance(1)

    def test_advance_on_inactive_scope_raises(self):
        with _rt(256) as rt:
            specs, lifetimes = self._specs_and_lifetimes()
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes,
                                    page_working_bytes=0) as scope:
                pass
        with self.assertRaisesRegex(RuntimeError, "No active scratch lifetime plan"):
            scope.advance(1)

    def test_advance_non_monotonic_raises(self):
        with _rt(256) as rt:
            specs, lifetimes = self._specs_and_lifetimes()
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes,
                                    page_working_bytes=0) as scope:
                scope.advance(2)
                with self.assertRaisesRegex(ValueError, "monotonically"):
                    scope.advance(1)

    def test_view_outside_lifetime_raises(self):
        with _rt(256) as rt:
            specs, lifetimes = self._specs_and_lifetimes()
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes,
                                    page_working_bytes=0) as scope:
                scope.advance(2)
                # "a" is live 0-1, so at phase 2 it is dead.
                with self.assertRaisesRegex(RuntimeError, "not live"):
                    scope.view("a")

    def test_view_inside_lifetime_returns_array(self):
        with _rt(256) as rt:
            specs, lifetimes = self._specs_and_lifetimes()
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes,
                                    page_working_bytes=0) as scope:
                scope.advance(0)
                v = scope.view("a")
                v.fill(5)
                np.testing.assert_array_equal(scope.view("a"), [5, 5, 5, 5])

    def test_disjoint_views_share_physical_memory(self):
        """When lifetimes do not overlap, b reuses a's physical offset."""
        specs = (ScratchSpec("a", "float32", (4,)), ScratchSpec("b", "float32", (4,)))
        lifetimes = (ScratchLifetime("a", 0, 0), ScratchLifetime("b", 1, 1))
        with _rt(256) as rt:
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes,
                                    page_working_bytes=0) as scope:
                scope.advance(0)
                scope.view("a").fill(3)
                ptr_a = scope.view("a").ctypes.data
                scope.advance(1)
                ptr_b = scope.view("b").ctypes.data
                self.assertEqual(ptr_a, ptr_b)

    def test_overlapping_views_distinct_physical_memory(self):
        """Overlapping lifetimes must receive distinct offsets."""
        specs = (ScratchSpec("a", "float32", (4,)), ScratchSpec("b", "float32", (4,)))
        lifetimes = (ScratchLifetime("a", 0, 2), ScratchLifetime("b", 0, 2))
        with _rt(256) as rt:
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes,
                                    page_working_bytes=0) as scope:
                scope.advance(0)
                ptr_a = scope.view("a").ctypes.data
                ptr_b = scope.view("b").ctypes.data
                self.assertNotEqual(ptr_a, ptr_b)

    def test_pool_fully_released_after_lifetime_scope(self):
        with _rt(256) as rt:
            specs, lifetimes = self._specs_and_lifetimes()
            with DeviceComputeScope(rt, specs, lifetimes=lifetimes, page_working_bytes=0):
                pass
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
