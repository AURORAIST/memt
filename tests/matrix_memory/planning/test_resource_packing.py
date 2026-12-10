"""Resource snapshots reserve required evictable Pages and simulate joint best-fit."""

import unittest
from types import SimpleNamespace

from memt_stack.matrix_memory.planning.live.resource_availability import ResourceObservation


class ResourcePackingTests(unittest.TestCase):
    def test_joint_best_fit_rejects_individually_fitting_but_unpackable_requests(self):
        observation = ResourceObservation(
            alignment=1,
            reclaimable_ranges=((0, 10), (20, 10), (40, 10)),
            protected_bytes=0,
            protected_resident_bytes=0,
            residency_capacity_bytes=128,
            fixed_inputs=frozenset(),
            valid_versions=frozenset(),
        )
        pages = tuple(
            SimpleNamespace(page_version_id=f"p{i}", byte_length=6, dtype="float32")
            for i in range(4)
        )
        tile = SimpleNamespace(input_pages=pages, output_bytes=0, workspace_bytes=0)
        self.assertEqual(observation.obstruction(tile, "float32"), "aligned joint allocation")

    def test_candidate_required_evictable_page_stays_at_its_real_offset(self):
        page = SimpleNamespace(page_version_id="warm", byte_length=8, dtype="float32")
        tile = SimpleNamespace(input_pages=(page,), output_bytes=8, workspace_bytes=0)
        observation = ResourceObservation(
            alignment=1,
            reclaimable_ranges=((0, 8), (16, 8)),
            protected_bytes=0,
            protected_resident_bytes=0,
            residency_capacity_bytes=32,
            fixed_inputs=frozenset(),
            valid_versions=frozenset({"warm"}),
            evictable_ranges=(("warm", 0, 8),),
        )
        self.assertIsNone(observation.obstruction(tile, "float32"))

        no_output_space = ResourceObservation(
            alignment=1,
            reclaimable_ranges=((0, 8),),
            protected_bytes=0,
            protected_resident_bytes=0,
            residency_capacity_bytes=32,
            fixed_inputs=frozenset(),
            valid_versions=frozenset({"warm"}),
            evictable_ranges=(("warm", 0, 8),),
        )
        self.assertEqual(no_output_space.obstruction(tile, "float32"), "pool capacity")

    def test_uploading_versions_are_available_for_transfer_cost(self):
        observation = ResourceObservation(
            alignment=1,
            reclaimable_ranges=(),
            protected_bytes=8,
            protected_resident_bytes=8,
            residency_capacity_bytes=16,
            fixed_inputs=frozenset({"uploading"}),
            valid_versions=frozenset(),
        )
        self.assertEqual(observation.available_versions, frozenset({"uploading"}))


if __name__ == "__main__":
    unittest.main()
