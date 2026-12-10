import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from memt_stack.matrix_memory.planning.batch.page_graph_arena import (
    PageGraphArena,
    PageGraphSlot,
    page_graph_batch_enabled,
    page_graph_cross_lane_enabled,
    page_graph_enabled,
    page_graph_nonjoint_enabled,
    page_graph_transport_enabled,
)


def _runtime(runtime_id="runtime-test"):
    return SimpleNamespace(runtime_id=runtime_id)


def _slot(arena, *, lane="lane-a", rows=4, cols=8, tokens=1, heads=2):
    return arena.slot(
        lane=lane, family="qwen", device=torch.device("cpu"), rows=rows,
        cols=cols, tokens=tokens, heads=heads, head_cols=cols, fused=True,
    )


class PageGraphSwitchTests(unittest.TestCase):
    def test_switch_defaults_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(page_graph_enabled())

    def test_switch_requires_explicit_one(self):
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH": "1"}):
            self.assertTrue(page_graph_enabled())
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH": "0"}):
            self.assertFalse(page_graph_enabled())

    def test_transport_switch_is_separate(self):
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH": "1"}, clear=True):
            self.assertFalse(page_graph_transport_enabled())

    def test_nonjoint_switch_requires_both_switches(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(page_graph_nonjoint_enabled())
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH_NONJOINT": "1"}):
            self.assertFalse(page_graph_nonjoint_enabled())
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH": "1"}):
            self.assertFalse(page_graph_nonjoint_enabled())
        with patch.dict(
            os.environ, {"MEMT_PAGE_GRAPH": "1", "MEMT_PAGE_GRAPH_NONJOINT": "1"}
        ):
            self.assertTrue(page_graph_nonjoint_enabled())

    def test_batch_switch_defaults_off(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(page_graph_batch_enabled())
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH_BATCH": "1"}):
            self.assertTrue(page_graph_batch_enabled())
        with patch.dict(os.environ, {"MEMT_PAGE_GRAPH_TRANSPORT": "1"}):
            self.assertTrue(page_graph_transport_enabled())

    def test_cross_lane_switch_requires_batch_and_transport(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(page_graph_cross_lane_enabled())
        with patch.dict(
            os.environ, {"MEMT_PAGE_GRAPH_CROSS_LANE": "1"}, clear=True
        ):
            self.assertFalse(page_graph_cross_lane_enabled())
        with patch.dict(
            os.environ,
            {"MEMT_PAGE_GRAPH_CROSS_LANE": "1", "MEMT_PAGE_GRAPH_BATCH": "1"},
            clear=True,
        ):
            self.assertFalse(page_graph_cross_lane_enabled())
        with patch.dict(
            os.environ,
            {
                "MEMT_PAGE_GRAPH_CROSS_LANE": "1",
                "MEMT_PAGE_GRAPH_BATCH": "1",
                "MEMT_PAGE_GRAPH_TRANSPORT": "1",
            },
            clear=True,
        ):
            self.assertTrue(page_graph_cross_lane_enabled())


class PageGraphArenaTests(unittest.TestCase):
    def test_slot_identity_reuses_and_separates(self):
        arena = PageGraphArena(_runtime())
        first = _slot(arena)
        self.assertIs(first, _slot(arena))
        self.assertIsNot(first, _slot(arena, lane="lane-b"))
        self.assertIsNot(first, _slot(arena, rows=8))
        self.assertIsNot(first, _slot(arena, tokens=2))

    def test_slots_are_bounded(self):
        arena = PageGraphArena(_runtime(), max_slots=2)
        _slot(arena, lane="a")
        _slot(arena, lane="b")
        _slot(arena, lane="c")
        self.assertEqual(len(arena._slots), 2)
        self.assertEqual(arena.stats()["slots"], 2)

    def test_arenas_do_not_share_slots(self):
        one = _slot(PageGraphArena(_runtime("r1")))
        two = _slot(PageGraphArena(_runtime("r2")))
        self.assertIsNot(one, two)


class PageGraphSlotBufferTests(unittest.TestCase):
    def setUp(self):
        self.slot = PageGraphSlot(
            PageGraphKeyStub(), max_graphs=2,
        )

    def test_put_copies_into_a_stable_buffer(self):
        first = torch.arange(8, dtype=torch.float32)
        buffer = self.slot.put("key", first)
        self.assertTrue(torch.equal(buffer, first))
        second = torch.ones(8, dtype=torch.float32)
        again = self.slot.put("key", second)
        self.assertIs(buffer, again)
        self.assertTrue(torch.equal(again, second))
        self.assertEqual(again.data_ptr(), buffer.data_ptr())

    def test_put_rejects_geometry_change(self):
        self.slot.put("key", torch.zeros(8))
        with self.assertRaises(RuntimeError):
            self.slot.put("key", torch.zeros(9))

    def test_reads_buffer_is_reused(self):
        reads = self.slot.ensure_reads((1, 1, 2, 4), torch.bfloat16, torch.device("cpu"))
        self.assertTrue(torch.equal(
            reads, self.slot.ensure_reads((1, 1, 2, 4), torch.bfloat16, torch.device("cpu"))
        ))
        with self.assertRaises(RuntimeError):
            self.slot.ensure_reads((1, 2, 2, 4), torch.bfloat16, torch.device("cpu"))


class PageGraphFallbackTests(unittest.TestCase):
    def setUp(self):
        self.slot = PageGraphSlot(PageGraphKeyStub(), max_graphs=1)
        self.source = torch.zeros((4, 8))
        self.output = torch.zeros((4, 8))
        self.calls = []

    def _launch(self, source, output):
        self.calls.append((source.data_ptr(), output.data_ptr()))

    def test_cpu_device_falls_back_without_a_graph(self):
        self.slot.run_or_capture(0, self.source, self.output, self._launch)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.slot.captures, 0)
        self.assertEqual(self.slot.replays, 0)
        self.assertEqual(self.slot.fallbacks, 1)

    def test_disabled_slot_always_falls_back(self):
        self.slot.disabled = True
        self.slot.run_or_capture(0, self.source, self.output, self._launch)
        self.slot.run_or_capture(0, self.source, self.output, self._launch)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.slot.fallbacks, 2)

    def test_graph_budget_exhaustion_falls_back(self):
        # Pretend the device is CUDA so the budget branch is reachable without
        # a GPU; the budget is already full so capture is never attempted.
        fake = _FakeCudaTensor(self.source)
        self.slot.graphs[1] = object()
        self.slot.run_or_capture(0, fake, fake, self._launch)
        self.assertEqual(self.slot.captures, 0)
        self.assertEqual(self.slot.fallbacks, 1)
        self.assertEqual(self.slot.fallback_reason, "graph budget exhausted")

    def test_batch_collect_waits_once_per_page(self):
        waits = []

        class _Event:
            def synchronize(self):
                waits.append(1)

        host_out = torch.arange(4, dtype=torch.float32)
        out = PageGraphSlot.collect(("batch", _Event(), host_out))
        self.assertEqual(waits, [1])
        self.assertEqual(out.tolist(), [0.0, 1.0, 2.0, 3.0])

    def test_empty_batch_has_no_work(self):
        self.assertEqual(self.slot.submit_batch([]), [])
        self.assertEqual(self.slot.fallbacks, 0)

    def test_stats_reports_fallbacks(self):
        self.slot.run_or_capture(0, self.source, self.output, self._launch)
        stats = self.slot.stats()
        self.assertEqual(stats["fallbacks"], 1)
        self.assertEqual(stats["graphs"], 0)
        self.assertIsNone(stats["fallback_reason"])


class _FakeCudaTensor:
    device = SimpleNamespace(type="cuda")

    def __init__(self, tensor):
        self._tensor = tensor

    def data_ptr(self):
        return self._tensor.data_ptr()

    def numel(self):
        return self._tensor.numel()


class PageGraphKeyStub:
    runtime_id = "runtime-test"
    lane = "lane-a"
    family = "qwen"
    device_index = 0
    rows = 4
    cols = 8
    tokens = 1
    heads = 2
    head_cols = 8
    fused = True

    def __eq__(self, other):
        return isinstance(other, PageGraphKeyStub)

    def __hash__(self):
        return 1


if __name__ == "__main__":
    unittest.main()
