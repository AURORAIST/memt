import numpy as np
import pytest

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning.update.update_admission import UpdateAdmission
from memt_stack.matrix_memory.planning.update.update_compiler import (
    UpdateSpec,
    compile_snapshot_update,
)
from memt_stack.matrix_memory.planning.update.update_executor import stage_update


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class DuplicateLocator(Policy):
    def consumers_of(self, version, bound_plan):
        q = version.page_key.coordinate
        return (q, q, (-1,), (999,), (0,))


@pytest.mark.parametrize("policy", [Policy(), DuplicateLocator()])
@pytest.mark.parametrize(
    "schedule,window,expected_first",
    [
        ("fifo", 2, (0,)),
        ("vabp", 2, (0,)),
        ("ve-vabp", 2, (5,)),
        ("ve-vabp", 1, (0,)),
    ],
)
def test_resident_discovery_and_exactly_once(policy, schedule, window, expected_first):
    d = MatrixDescriptor("float32", (12,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(12, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            with h.lease_device_page((5,), snapshot=old):
                pass
            bound = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            order = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            summary = stage_update(
                tx, UpdateAdmission(bound, policy), kernel, schedule=schedule, ready_window=window
            )
            assert summary.tile_count == 6
            assert order[0] == expected_first
            assert sorted(order) == [(i,) for i in range(6)]
            tx.commit()
            np.testing.assert_array_equal(h.read(), original + 1)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


@pytest.mark.parametrize("early_close", [False, True])
def test_discovery_budget_exhaustion_releases_index(early_close, monkeypatch):
    from contextlib import closing

    from memt_stack.matrix_memory.planning.update.update_scheduler import iter_evolution_candidates

    d = MatrixDescriptor("float32", (12,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(12, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old:
            with h.lease_device_page((5,), snapshot=old):
                pass
            bound = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            admission = UpdateAdmission(bound, Policy())
            reserve = rt._try_reserve_planning_entries
            rejected = []

            def limited(count):
                if count >= 2:
                    rejected.append(count)
                    return False
                return reserve(count)

            monkeypatch.setattr(rt, "_try_reserve_planning_entries", limited)
            baseline = rt._planning_metadata_entries
            with closing(iter_evolution_candidates(admission, ready_window=2)) as candidates:
                first = next(candidates).coordinate
                assert first == (0,)
                if not early_close:
                    assert [first] + [c.coordinate for c in candidates] == [(i,) for i in range(6)]
            assert rejected
            assert rt._planning_metadata_entries == baseline


def test_discovery_index_charge_released_on_close():
    from contextlib import closing

    from memt_stack.matrix_memory.planning.update.update_scheduler import iter_evolution_candidates

    d = MatrixDescriptor("float32", (12,), (2,), LayoutDescriptor("c", (0,), 0))
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, np.arange(12, dtype=np.float32))
        with h.snapshot() as old:
            with h.lease_device_page((5,), snapshot=old):
                pass
            bound = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            baseline = rt._planning_metadata_entries
            with closing(
                iter_evolution_candidates(UpdateAdmission(bound, Policy()), ready_window=2)
            ) as candidates:
                assert next(candidates).coordinate == (5,)
                assert rt._planning_metadata_entries > baseline
            assert rt._planning_metadata_entries == baseline


@pytest.mark.parametrize("schedule,window", [("vabp", 6), ("ve-vabp", 2)])
@pytest.mark.parametrize("authorized,expected", [(False, (0,)), (True, (5,))])
def test_protected_scheduler_scores_only_lane_authorized_residents(
    schedule, window, authorized, expected
):
    from contextlib import closing

    from memt_stack.matrix_memory.planning.batch.completion import _ProtectedPlanning
    from memt_stack.matrix_memory.planning.update.update_scheduler import iter_update_candidates

    d = MatrixDescriptor("float32", (12,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(12, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old:
            with h.lease_device_page((5,), snapshot=old):
                pass
            version = h._resolve_page_version((5,), old).page_version_id
            bound = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            admission = UpdateAdmission(bound, Policy())
            allowed = frozenset({version}) if authorized else frozenset()
            protected = _ProtectedPlanning(tile_entries=32, credits=256)
            with closing(
                iter_update_candidates(
                    admission,
                    schedule=schedule,
                    ready_window=window,
                    protected=protected,
                    available_versions=allowed,
                )
            ) as candidates:
                assert next(candidates).coordinate == expected
            assert protected.used == 0
