import unittest

from memt_stack.matrix_memory import (
    LayoutDescriptor, MatrixDescriptor, PageKey, PageMap,
    Region, Manifest, PageVersion, SegmentVersion,
)
from memt_stack.matrix_memory.core.page_resolver import PageResolver


def descriptor(shape, page_shape, dtype="float32", axis_order=None):
    rank = len(shape)
    if axis_order is None:
        axis_order = tuple(range(rank))
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("row-major-logical", tuple(axis_order), 0),
    )


class DescriptorTests(unittest.TestCase):
    def test_rank2_page_grid_and_count(self):
        d = descriptor((10, 7), (4, 3))
        self.assertEqual(d.page_grid, (3, 3))
        self.assertEqual(d.page_count, 9)
        self.assertEqual(d.logical_nbytes, 10 * 7 * 4)

    def test_rank3_page_grid(self):
        d = descriptor((8, 64, 128), (1, 64, 32))
        self.assertEqual(d.page_grid, (8, 1, 4))
        self.assertEqual(d.page_count, 32)

    def test_boundary_page_valid_region(self):
        d = descriptor((10, 7), (4, 3))
        r = d.page_valid_region((2, 2))
        self.assertEqual(r.starts, (8, 6))
        self.assertEqual(r.stops, (10, 7))
        self.assertEqual(r.shape, (2, 1))

    def test_zero_dimension_has_zero_pages(self):
        d = descriptor((0, 7), (4, 3))
        self.assertEqual(d.page_grid, (0, 3))
        self.assertEqual(d.page_count, 0)
        self.assertEqual(tuple(PageResolver.enumerate_pages("o", "s", d)), ())


    def test_descriptor_normalizes_mutable_sequences(self):
        shape = [4, 5]
        page_shape = [2, 3]
        axis_order = [1, 0]
        layout = LayoutDescriptor("column-major-logical", axis_order, 0)
        d = MatrixDescriptor("float32", shape, page_shape, layout)
        shape[0] = 99
        page_shape[0] = 99
        axis_order[0] = 0
        self.assertEqual(d.shape, (4, 5))
        self.assertEqual(d.page_shape, (2, 3))
        self.assertEqual(d.layout.axis_order, (1, 0))

    def test_reject_invalid_descriptor(self):
        with self.assertRaises(ValueError):
            descriptor((4, 4), (2,))
        with self.assertRaises(ValueError):
            descriptor((4, 4), (2, 2), axis_order=(0, 0))
        with self.assertRaises(ValueError):
            descriptor((4, 4), (0, 2))


class RegionTests(unittest.TestCase):
    def test_region_from_slices(self):
        r = Region.from_slices((slice(2, 8), slice(1, 6)), (10, 7))
        self.assertEqual(r.shape, (6, 5))
        self.assertEqual(r.size, 30)

    def test_reject_strided_region(self):
        with self.assertRaises(ValueError):
            Region.from_slices((slice(0, 5, 2), slice(0, 3)), (10, 7))

    def test_reject_out_of_bounds(self):
        with self.assertRaises(ValueError):
            Region.from_slices((slice(0, 11), slice(0, 3)), (10, 7))


class ResolverTests(unittest.TestCase):
    def test_enumerate_rank2_pages(self):
        d = descriptor((10, 7), (4, 3))
        pages = tuple(PageResolver.enumerate_pages("obj", "seg", d))
        self.assertEqual(len(pages), 9)
        self.assertEqual(pages[0].page_key.coordinate, (0, 0))
        self.assertEqual(pages[-1].page_key.coordinate, (2, 2))
        self.assertEqual(pages[-1].valid_region.shape, (2, 1))

    def test_resolve_cross_page_region(self):
        d = descriptor((10, 7), (4, 3))
        request = Region((3, 2), (9, 6))
        fragments = PageResolver.resolve("obj", "seg", request, d)

        self.assertEqual(len(fragments), 6)
        self.assertEqual(
            [f.page_key.coordinate for f in fragments],
            [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)],
        )

        # Every fragment's output coordinates are local to the requested region.
        self.assertEqual(fragments[0].global_region.starts, (3, 2))
        self.assertEqual(fragments[0].global_region.stops, (4, 3))
        self.assertEqual(fragments[0].page_local_region.starts, (3, 2))
        self.assertEqual(fragments[0].output_region.starts, (0, 0))
        self.assertEqual(fragments[-1].global_region.stops, (9, 6))

    def test_iter_resolve_matches_materialized_resolve_lazily(self):
        d = descriptor((10, 7), (4, 3))
        request = Region((3, 2), (9, 6))
        lazy = PageResolver.iter_resolve("obj", "seg", request, d)
        self.assertTrue(iter(lazy) is lazy)
        self.assertEqual(tuple(lazy), PageResolver.resolve("obj", "seg", request, d))

    def test_resolve_exact_page_boundary(self):
        d = descriptor((10, 7), (4, 3))
        fragments = PageResolver.resolve(
            "obj", "seg", Region((4, 3), (8, 6)), d
        )
        self.assertEqual(len(fragments), 1)
        self.assertEqual(fragments[0].page_key.coordinate, (1, 1))
        self.assertEqual(fragments[0].page_local_region.shape, (4, 3))
        self.assertEqual(fragments[0].output_region.shape, (4, 3))

    def test_resolve_rank3_region(self):
        d = descriptor((8, 64, 128), (1, 64, 32))
        fragments = PageResolver.resolve(
            "obj", "seg", Region((2, 0, 16), (4, 64, 80)), d
        )
        self.assertEqual(len(fragments), 6)
        self.assertEqual(
            [f.page_key.coordinate for f in fragments],
            [(2, 0, 0), (2, 0, 1), (2, 0, 2),
             (3, 0, 0), (3, 0, 1), (3, 0, 2)],
        )

    def test_empty_region_returns_no_fragments(self):
        d = descriptor((10, 7), (4, 3))
        self.assertEqual(
            PageResolver.resolve("obj", "seg", Region((2, 3), (2, 6)), d),
            (),
        )

    def test_reject_wrong_rank_and_out_of_bounds(self):
        d = descriptor((10, 7), (4, 3))
        with self.assertRaises(ValueError):
            PageResolver.resolve("obj", "seg", Region((0,), (2,)), d)
        with self.assertRaises(ValueError):
            PageResolver.resolve("obj", "seg", Region((0, 0), (11, 3)), d)


class MetadataTests(unittest.TestCase):
    def test_page_map_is_immutable_by_update(self):
        k0 = PageKey("o", "s", (0, 0))
        k1 = PageKey("o", "s", (0, 1))
        original = PageMap(((k0, "v0"),))
        updated = original.with_updates({k1: "v1", k0: "v0-new"})

        self.assertEqual(len(original), 1)
        self.assertEqual(original.require(k0), "v0")
        self.assertEqual(len(updated), 2)
        self.assertEqual(updated.require(k0), "v0-new")
        self.assertEqual(updated.require(k1), "v1")

    def test_page_map_binary_search_lookup_after_sorting(self):
        entries = tuple(
            (PageKey("o", "s", (0, index)), f"v{index}")
            for index in range(1000)
        )
        page_map = PageMap(tuple(reversed(entries)))
        self.assertEqual(page_map.get(PageKey("o", "s", (0, 0))), "v0")
        self.assertEqual(page_map.get(PageKey("o", "s", (0, 999))), "v999")
        self.assertIsNone(page_map.get(PageKey("o", "s", (1, 0))))

    def test_page_map_reject_duplicate_keys(self):
        key = PageKey("o", "s", (0,))
        with self.assertRaises(ValueError):
            PageMap(((key, "v0"), (key, "v1")))

    def test_metadata_objects_validate(self):
        key = PageKey("o", "s", (0, 0))
        page = PageVersion("pv0", key, 0, Region((0, 0), (4, 3)), "float32")
        page_map = PageMap(((key, page.page_version_id),))
        segment = SegmentVersion("sv0", (4, 3), 0, page_map)
        manifest = Manifest("m0", "o", 0, None, segment.segment_version_id)
        self.assertEqual(manifest.generation, 0)
        with self.assertRaises(ValueError):
            Manifest("m1", "o", 1, None, "sv1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
