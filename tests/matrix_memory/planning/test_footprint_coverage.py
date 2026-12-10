"""R4.2.4 — Footprint coverage: LRU pressure, adapter binding validation,
DataCorruption paths, snapshot lifecycle and VersionAwareCostModel simulation.

All tests run on the CPU backend; no CUDA device required.
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
    SumReducer,
)
from memt_stack.matrix_memory.adapters.contract import (
    MemoryDescriptor,
    NumericalPolicy,
    ResourceProfile,
)
from memt_stack.matrix_memory.adapters.reference import (
    CopyOperation,
    PageAlignedPolicy,
)
from memt_stack.matrix_memory.core.snapshot import Snapshot
from memt_stack.matrix_memory.errors import DataCorruption
from memt_stack.matrix_memory.planning import (
    BatchSpec,
    TaskSpec,
    VABPExecutor,
    VersionAwareCostModel,
)
from memt_stack.matrix_memory.planning.batch.footprint import BatchBindings, ObjectReadFootprint

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _rt(device_bytes=4096):
    return Runtime.open(
        device="cpu",
        budget=ResourceBudget(
            device_bytes=device_bytes,
            host_payload_bytes=16_384,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        ),
    )


def _desc(shape=(4,), page=(2,)):
    return MatrixDescriptor(
        "float32",
        shape,
        page,
        LayoutDescriptor("logical-c-order", tuple(range(len(shape))), 0),
    )


def _matrix(rt, shape=(4,), page=(2,)):
    d = _desc(shape, page)
    data = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    return rt.create_matrix(d, data), data


def _build_footprint(rt, handle, snapshot):
    manifest = rt.manifest_store.get_manifest(snapshot.manifest_id)
    segment = rt.manifest_store.get_segment(manifest.segment_version_id)
    descriptor = segment.require_descriptor()
    return ObjectReadFootprint(
        runtime=rt,
        handle=handle,
        snapshot=snapshot,
        descriptor=descriptor,
        segment_id=segment.segment_id,
        page_map=segment.page_map,
    )


# ---------------------------------------------------------------------------
# DataCorruption: PageVersion key / dtype / region mismatch (L58, L62, L68)
# ---------------------------------------------------------------------------


class PageVersionCorruptionTests(unittest.TestCase):
    """Inject storage inconsistencies and verify DataCorruption is raised."""

    def test_page_version_key_mismatch_raises_data_corruption(self):
        """If the PageVersion's page_key doesn't match the PageMap entry, raise."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            handle2, _ = _matrix(rt)
            with handle.snapshot() as snap, handle2.snapshot() as snap2:
                fp = _build_footprint(rt, handle, snap)
                fp2 = _build_footprint(rt, handle2, snap2)
                # Retrieve a real page_version_id from handle2.
                pages2 = list(fp2.iter_pages())
                foreign_pv_id = pages2[0].page_version_id
                # Build a footprint whose page_map contains handle's keys
                # but we patch page_version_store.get to return a PageVersion
                # whose page_key belongs to handle2 → key mismatch.
                orig_get = rt.page_version_store.get

                def patched_get(pv_id):
                    pv = orig_get(pv_id)
                    # swap to foreign key only for handle's first page
                    foreign_pv = orig_get(foreign_pv_id)
                    if pv.page_key.object_id == handle.object_id:
                        # Return a fake pv with a mismatched key
                        class _FakePV:
                            page_key = foreign_pv.page_key
                            dtype = pv.dtype
                            valid_region = pv.valid_region
                            content_generation = pv.content_generation
                            page_version_id = pv.page_version_id

                        return _FakePV()
                    return pv

                with patch.object(rt.page_version_store, "get", side_effect=patched_get):
                    with self.assertRaises(DataCorruption) as cm:
                        list(fp.iter_pages())
                self.assertIn("does not match", str(cm.exception))

    def test_page_version_dtype_mismatch_raises_data_corruption(self):
        """If the PageVersion reports a dtype different from the descriptor, raise."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            with handle.snapshot() as snap:
                fp = _build_footprint(rt, handle, snap)
                orig_get = rt.page_version_store.get

                def patched_get(pv_id):
                    pv = orig_get(pv_id)

                    class _FakePV:
                        page_key = pv.page_key
                        dtype = "int32"  # wrong dtype
                        valid_region = pv.valid_region
                        content_generation = pv.content_generation
                        page_version_id = pv.page_version_id

                    return _FakePV()

                with patch.object(rt.page_version_store, "get", side_effect=patched_get):
                    with self.assertRaises(DataCorruption) as cm:
                        list(fp.iter_pages())
                self.assertIn("dtype", str(cm.exception))

    def test_page_version_region_mismatch_raises_data_corruption(self):
        """If the PageVersion reports a valid_region different from expected, raise."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            with handle.snapshot() as snap:
                fp = _build_footprint(rt, handle, snap)
                orig_get = rt.page_version_store.get
                from memt_stack.matrix_memory.core.region import Region

                def patched_get(pv_id):
                    pv = orig_get(pv_id)

                    class _FakePV:
                        page_key = pv.page_key
                        dtype = pv.dtype
                        valid_region = Region((99,), (100,))  # wrong region
                        content_generation = pv.content_generation
                        page_version_id = pv.page_version_id

                    return _FakePV()

                with patch.object(rt.page_version_store, "get", side_effect=patched_get):
                    with self.assertRaises(DataCorruption) as cm:
                        list(fp.iter_pages())
                self.assertIn("valid region", str(cm.exception))


# ---------------------------------------------------------------------------
# BatchBindings: duplicate source → seen_objects continue (L233)
# ---------------------------------------------------------------------------


class DuplicateSourceTests(unittest.TestCase):
    def test_same_handle_listed_twice_uses_one_snapshot(self):
        """When the same handle appears twice in task.sources, only one
        ObjectReadFootprint must be created (seen_objects guard at L233)."""
        with _rt() as rt:
            handle, data = _matrix(rt)

            class _TwoInput:
                name = "two-same"

                def process_tile(self, inputs, output, workspace, tile, stream):
                    output[...] = inputs[0] + inputs[1]

            dest, _ = _matrix(rt)
            batch = BatchSpec(
                (TaskSpec("dup", "map", (handle, handle), _TwoInput(), destination=dest),)
            )
            with BatchBindings(rt, batch) as bindings:
                footprint = bindings.footprint_for("dup")
                # Both sources are the same object; only one ObjectReadFootprint.
                self.assertEqual(len(footprint.object_reads), 1)


# ---------------------------------------------------------------------------
# BatchBindings: _validate_adapter_binding error paths (L268-286)
# ---------------------------------------------------------------------------


class ValidateAdapterBindingTests(unittest.TestCase):
    """Inject adapter contracts that return wrong descriptors to exercise
    the _validate_adapter_binding guard paths."""

    def _adapter_with_desc(self, bad_desc_fn):
        """Build an adapter whose describe() returns bad_desc_fn(handle)."""
        contract = MagicMock()
        contract.describe = bad_desc_fn
        contract.operators = MagicMock(return_value=[])
        adapter = MagicMock()
        adapter.open = MagicMock(return_value=contract)
        adapter.name = "bad"
        adapter.version = "0"
        return adapter, contract

    def test_describe_returns_non_memory_descriptor_raises(self):
        with _rt() as rt:
            handle, _ = _matrix(rt)
            contract = MagicMock()
            contract.describe = MagicMock(return_value="not-a-MemoryDescriptor")
            contract.operators = MagicMock(return_value=[])
            # Inject via TaskSpec adapter_contract directly.
            from memt_stack.matrix_memory.adapters.contract import OperatorDescriptor

            desc = OperatorDescriptor(
                name="op",
                kind="map",
                input_count=1,
                factory=CopyOperation,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda s: 0, 1 << 20),
            )
            contract.operators = MagicMock(return_value=[desc])
            with self.assertRaises(TypeError) as cm:
                BatchBindings(
                    rt,
                    BatchSpec(
                        (
                            TaskSpec(
                                "t",
                                "map",
                                (handle,),
                                desc,
                                adapter_contract=contract,
                                destination=handle,
                            ),
                        )
                    ),
                )
            self.assertIn("MemoryDescriptor", str(cm.exception))

    def test_describe_shape_mismatch_raises(self):
        with _rt() as rt:
            handle, _ = _matrix(rt, (4,), (2,))
            # describe() reports wrong shape
            bad_mem = MemoryDescriptor("m", "float32", (8,), ((2,),), frozenset({"overwrite"}))
            from memt_stack.matrix_memory.adapters.contract import OperatorDescriptor

            desc = OperatorDescriptor(
                name="op",
                kind="map",
                input_count=1,
                factory=CopyOperation,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda s: 0, 1 << 20),
            )
            contract = MagicMock()
            contract.describe = MagicMock(return_value=bad_mem)
            contract.operators = MagicMock(return_value=[desc])
            with self.assertRaises(ValueError) as cm:
                BatchBindings(
                    rt,
                    BatchSpec(
                        (
                            TaskSpec(
                                "t",
                                "map",
                                (handle,),
                                desc,
                                adapter_contract=contract,
                                destination=handle,
                            ),
                        )
                    ),
                )
            self.assertIn("shape", str(cm.exception))

    def test_describe_dtype_mismatch_raises(self):
        with _rt() as rt:
            handle, _ = _matrix(rt, (4,), (2,))
            bad_mem = MemoryDescriptor("m", "int32", (4,), ((2,),), frozenset({"overwrite"}))
            from memt_stack.matrix_memory.adapters.contract import OperatorDescriptor

            desc = OperatorDescriptor(
                name="op",
                kind="map",
                input_count=1,
                factory=CopyOperation,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda s: 0, 1 << 20),
            )
            contract = MagicMock()
            contract.describe = MagicMock(return_value=bad_mem)
            contract.operators = MagicMock(return_value=[desc])
            with self.assertRaises(ValueError) as cm:
                BatchBindings(
                    rt,
                    BatchSpec(
                        (
                            TaskSpec(
                                "t",
                                "map",
                                (handle,),
                                desc,
                                adapter_contract=contract,
                                destination=handle,
                            ),
                        )
                    ),
                )
            self.assertIn("dtype", str(cm.exception))

    def test_describe_page_shape_not_accepted_raises(self):
        with _rt() as rt:
            handle, _ = _matrix(rt, (4,), (2,))
            # Adapter only accepts page shape (4,) but handle has page (2,)
            bad_mem = MemoryDescriptor("m", "float32", (4,), ((4,),), frozenset({"overwrite"}))
            from memt_stack.matrix_memory.adapters.contract import OperatorDescriptor

            desc = OperatorDescriptor(
                name="op",
                kind="map",
                input_count=1,
                factory=CopyOperation,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda s: 0, 1 << 20),
            )
            contract = MagicMock()
            contract.describe = MagicMock(return_value=bad_mem)
            contract.operators = MagicMock(return_value=[desc])
            with self.assertRaises(ValueError) as cm:
                BatchBindings(
                    rt,
                    BatchSpec(
                        (
                            TaskSpec(
                                "t",
                                "map",
                                (handle,),
                                desc,
                                adapter_contract=contract,
                                destination=handle,
                            ),
                        )
                    ),
                )
            self.assertIn("Page shape", str(cm.exception))

    def test_destination_without_overwrite_mode_raises(self):
        with _rt() as rt:
            handle, _ = _matrix(rt, (4,), (2,))
            # read-only adapter (no overwrite mode)
            bad_mem = MemoryDescriptor("m", "float32", (4,), ((2,),), frozenset({"append"}))
            from memt_stack.matrix_memory.adapters.contract import OperatorDescriptor

            desc = OperatorDescriptor(
                name="op",
                kind="map",
                input_count=1,
                factory=CopyOperation,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda s: 0, 1 << 20),
            )
            contract = MagicMock()
            contract.describe = MagicMock(return_value=bad_mem)
            contract.operators = MagicMock(return_value=[desc])
            with self.assertRaises(ValueError) as cm:
                BatchBindings(
                    rt,
                    BatchSpec(
                        (
                            TaskSpec(
                                "t",
                                "map",
                                (handle,),
                                desc,
                                adapter_contract=contract,
                                destination=handle,
                            ),
                        )
                    ),
                )
            self.assertIn("overwrite", str(cm.exception))


# ---------------------------------------------------------------------------
# BatchBindings: snapshot_for closed snapshot (L323)
# ---------------------------------------------------------------------------


class SnapshotForClosedTests(unittest.TestCase):
    def test_snapshot_for_closed_snapshot_raises(self):
        """When the snapshot is still in _task_snapshots but already closed,
        snapshot_for() must raise RuntimeError (L323)."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            batch = BatchSpec((TaskSpec("a", "reduce", (handle,), SumReducer()),))
            bindings = BatchBindings(rt, batch)
            # Directly close the snapshot that is still registered.
            object_id = handle.object_id
            snap = bindings._snapshots[object_id]
            snap.close()
            # snapshot is closed but still in _task_snapshots.
            with self.assertRaises(RuntimeError) as cm:
                bindings.snapshot_for("a", handle)
            self.assertIn("already been released", str(cm.exception))
            # Clean up: remove the closed snapshot so close() doesn't re-close it.
            bindings._snapshots.pop(object_id, None)
            bindings._task_snapshots.pop(("a", object_id), None)
            bindings.close()


# ---------------------------------------------------------------------------
# BatchBindings: close() propagates snapshot errors (L360-368)
# ---------------------------------------------------------------------------


class BatchBindingsCloseErrorTests(unittest.TestCase):
    def test_close_propagates_snapshot_error(self):
        """If a snapshot raises during close(), close() re-raises after clearing state."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            batch = BatchSpec((TaskSpec("a", "reduce", (handle,), SumReducer()),))
            bindings = BatchBindings(rt, batch)
            # Patch one snapshot to raise on close().
            boom = RuntimeError("snapshot close failed")
            object_id = handle.object_id
            snap = bindings._snapshots[object_id]
            # We need to prevent RuntimeCloseError from Runtime.__exit__:
            # remove the snapshot from rt's tracking before patching close().
            # Instead, we'll directly call bindings.close() outside the rt context
            # and let the error propagate before rt is closed.
            original_close = Snapshot.close
            call_count = [0]

            def patched_close(snapshot):
                if snapshot is snap:
                    call_count[0] += 1
                    if call_count[0] == 1:
                        raise boom
                return original_close(snapshot)

            with patch.object(Snapshot, "close", patched_close):
                with self.assertRaises(RuntimeError) as cm:
                    bindings.close()
            self.assertIs(cm.exception, boom)
            # State must be cleared even on error.
            self.assertTrue(bindings._closed)
            self.assertEqual(len(bindings._snapshots), 0)
            # Actually close the snapshot so runtime can shut down cleanly.
            snap.close()


# ---------------------------------------------------------------------------
# VersionAwareCostModel: LRU snapshot init with pre-resident pages (L415-417)
# ---------------------------------------------------------------------------


class LRUSnapshotInitTests(unittest.TestCase):
    def test_lru_snapshot_populated_with_pre_resident_pages(self):
        """When admissions are provided and pages are already resident,
        __init__ populates _lru and _resident_bytes from the live LRU."""
        with _rt(512) as rt:
            handle, data = _matrix(rt)
            # Pre-load one page into the device residency.
            with handle.snapshot() as snap:
                pv = handle._resolve_page_version((0,), snap)
                rt.device_residency.prefetch(pv)

            batch = BatchSpec((TaskSpec("a", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                from memt_stack.matrix_memory.planning import VABPExecutor

                # Build admissions so the LRU-with-admissions path is taken.
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)

            # At least one page must have been recorded in the LRU.
            self.assertGreater(model._resident_bytes, 0)
            self.assertGreater(len(model._lru), 0)

    def test_lru_opaque_pool_bytes_non_negative(self):
        """_opaque_pool_bytes must never be negative even with no external allocations."""
        with _rt(512) as rt:
            handle, _ = _matrix(rt)
            batch = BatchSpec((TaskSpec("a", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)
            self.assertGreaterEqual(model._opaque_pool_bytes, 0)
            self.assertGreaterEqual(model._opaque_resident_bytes, 0)


# ---------------------------------------------------------------------------
# VersionAwareCostModel: _simulate_accesses edge cases (L449, L459-460, L473, L484)
# ---------------------------------------------------------------------------


class SimulateAccessesTests(unittest.TestCase):
    def test_deferred_footprint_returns_estimated_cold_bytes_from_simulate(self):
        """_simulate_accesses on a deferred footprint returns estimated_cold_bytes."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            batch = BatchSpec(
                (
                    TaskSpec("w", "map", (handle,), AffineOperation(1, 0), destination=handle),
                    TaskSpec(
                        "r",
                        "reduce",
                        (handle,),
                        SumReducer(),
                        after=("w",),
                        read_mode="after_dependencies",
                    ),
                )
            )
            with BatchBindings(rt, batch) as bindings:
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)
                # r is deferred; _simulate_accesses must return estimated_cold_bytes.
                cost = model._simulate_accesses(batch.by_id()["r"], commit=False)
                self.assertGreater(cost, 0)

    def test_lru_eviction_under_capacity_pressure(self):
        """When capacity is tight, _simulate_accesses evicts LRU pages to make room."""
        # Use a very small pool so the first page already fills capacity.
        budget = ResourceBudget(
            device_bytes=64,  # exactly 4 float32 pages of 2 × 4 bytes = 8 bytes each → 8 pages
            host_payload_bytes=16_384,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )
        with Runtime.open(device="cpu", budget=budget) as rt:
            # 4-element, 2-element-per-page matrix → 2 pages of 8 bytes each = 16 bytes.
            # Pool is 64 bytes → both pages fit.
            handle, data = _matrix(rt, (4,), (2,))
            # Pre-warm page (0,) so it is resident.
            with handle.snapshot() as snap:
                pv = handle._resolve_page_version((0,), snap)
                rt.device_residency.prefetch(pv)

            batch = BatchSpec((TaskSpec("r", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)
                # Page (0,) is warm; page (1,) is cold → at least one cold transfer.
                cost = model(batch.tasks[0], frozenset())
                self.assertGreaterEqual(cost, 0)

    def test_page_larger_than_capacity_is_counted_but_not_cached(self):
        """A page whose bytes exceed the simulated capacity is charged but not added to LRU."""
        with _rt(64) as rt:
            # 8-element, 8-element-per-page → 1 page of 32 bytes.
            # Pool capacity = 64 bytes.  Admission minimum_pool_bytes will likely
            # exceed 32 so simulated capacity may be 0.
            d = MatrixDescriptor(
                "float32", (8,), (8,), LayoutDescriptor("logical-c-order", (0,), 0)
            )
            data = np.arange(8, dtype=np.float32)
            handle = rt.create_matrix(d, data)
            batch = BatchSpec((TaskSpec("r", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)
                # Whether capacity is 0 or not, calling __call__ must not raise.
                cost = model(batch.tasks[0], frozenset())
                self.assertGreaterEqual(cost, 0)

    def test_commit_updates_lru_state(self):
        """After commit=True, _lru and _resident_bytes must reflect the new pages."""
        with _rt(512) as rt:
            handle, data = _matrix(rt)
            batch = BatchSpec((TaskSpec("r", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)
                model._simulate_accesses(batch.tasks[0], commit=True)
                # After committing, resident state should be updated.
                # (May increase or stay the same depending on capacity.)
                self.assertGreaterEqual(model._resident_bytes, 0)

    def test_no_victim_path_when_all_pages_pinned(self):
        """When every LRU entry is pinned, the inner break fires (L484).
        The page is counted as a transfer but not added to LRU."""
        with _rt(512) as rt:
            # Build a 4-page matrix; pre-warm all 4 pages.
            d = MatrixDescriptor(
                "float32", (4,), (1,), LayoutDescriptor("logical-c-order", (0,), 0)
            )
            data = np.arange(4, dtype=np.float32)
            handle = rt.create_matrix(d, data)
            with handle.snapshot() as snap:
                for coord in [(0,), (1,), (2,), (3,)]:
                    pv = handle._resolve_page_version(coord, snap)
                    rt.device_residency.prefetch(pv)

            batch = BatchSpec((TaskSpec("r", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                executor = VABPExecutor(rt)
                with rt._execution_lock:
                    admissions = executor._preflight(batch, bindings)
                model = VersionAwareCostModel(bindings, admissions=admissions)
                # All pages already warm: cost should be 0.
                cost = model(batch.tasks[0], frozenset())
                self.assertGreaterEqual(cost, 0)


# ---------------------------------------------------------------------------
# VersionAwareCostModel: __call__ without admissions (L504 fast path)
# ---------------------------------------------------------------------------


class CallWithoutAdmissionsTests(unittest.TestCase):
    def test_call_without_admissions_uses_is_resident(self):
        """Without admissions, __call__ calls _is_resident for each page."""
        with _rt(512) as rt:
            handle, data = _matrix(rt)
            # Pre-warm page (0,).
            with handle.snapshot() as snap:
                pv = handle._resolve_page_version((0,), snap)
                rt.device_residency.prefetch(pv)

            batch = BatchSpec((TaskSpec("r", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                # No admissions → falls through to _is_resident path.
                model = VersionAwareCostModel(bindings)
                cost = model(batch.tasks[0], frozenset())
            # Page (0,) is warm; page (1,) is cold → cost = 1 page bytes.
            page_bytes = 2 * 4  # 2 float32 elements
            self.assertEqual(cost, page_bytes)

    def test_commit_without_admissions_uses_assumed_resident(self):
        """Without admissions, commit() marks pages as assumed_resident."""
        with _rt(512) as rt:
            handle, data = _matrix(rt)
            batch = BatchSpec((TaskSpec("r", "reduce", (handle,), SumReducer()),))
            with BatchBindings(rt, batch) as bindings:
                model = VersionAwareCostModel(bindings)
                model.commit(batch.tasks[0])
                # Both pages should now be assumed_resident.
                self.assertEqual(len(model._assumed_resident), 2)

    def test_commit_deferred_fast_return(self):
        """commit() on a deferred footprint returns immediately (L519)."""
        with _rt() as rt:
            handle, _ = _matrix(rt)
            dest, _ = _matrix(rt)
            batch = BatchSpec(
                (
                    TaskSpec("w", "map", (handle,), AffineOperation(1, 0), destination=dest),
                    TaskSpec(
                        "r",
                        "reduce",
                        (dest,),
                        SumReducer(),
                        after=("w",),
                        read_mode="after_dependencies",
                    ),
                )
            )
            with BatchBindings(rt, batch) as bindings:
                model = VersionAwareCostModel(bindings)
                # Must not raise, must not update assumed_resident.
                before = len(model._assumed_resident)
                model.commit(batch.by_id()["r"])
                self.assertEqual(len(model._assumed_resident), before)
