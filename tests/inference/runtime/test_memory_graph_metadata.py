"""Delayed or failed metadata DMA cannot grow or prematurely recycle pinned sources."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from memt_stack.inference.runtime.execution.memory_graph import MemoryDecodeGraph


class Event:
    def __init__(self):
        self.done, self.records, self.waits, self.fail_record = False, 0, 0, False

    def query(self):
        return self.done

    def synchronize(self):
        self.waits += 1
        self.done = True

    def record(self):
        self.records += 1
        if self.fail_record:
            raise RuntimeError("injected Event record failure")
        self.done = False


class MemoryGraphMetadataTests(unittest.TestCase):
    def setUp(self):
        self.manager = MemoryDecodeGraph(SimpleNamespace())
        allocate = torch.empty
        self.enterContext(
            patch(
                "memt_stack.inference.runtime.execution.memory_graph.torch.empty",
                side_effect=lambda count, **kwargs: allocate(count, dtype=torch.int64),
            )
        )
        self.enterContext(
            patch(
                "memt_stack.inference.runtime.execution.memory_graph.torch.cuda.Event",
                side_effect=Event,
            )
        )

    def test_delayed_events_apply_backpressure_at_two_buffers(self):
        first = self.manager._metadata_buffer(6)
        second = self.manager._metadata_buffer(6)
        self.assertIs(self.manager._metadata_buffer(6), first)
        self.assertEqual(len(self.manager._host_buffers), 2)
        self.assertEqual(first[1].waits, 1)
        self.assertEqual(self.manager.metadata_backpressure, 1)
        first[1].record()
        self.assertIs(self.manager._metadata_buffer(6), second)
        self.assertEqual(second[1].waits, 1)

    def test_completed_source_is_reused_without_waiting(self):
        item = self.manager._metadata_buffer(6)
        item[1].done = True
        self.assertIs(self.manager._metadata_buffer(6), item)
        self.assertEqual(item[1].waits, 0)
        self.assertEqual(len(self.manager._host_buffers), 1)

    def test_layout_changes_do_not_create_an_unbounded_size_cache(self):
        self.manager._metadata_buffer(6)
        with self.assertRaisesRegex(RuntimeError, "layout changed"):
            self.manager._metadata_buffer(8)
        self.assertEqual(len(self.manager._host_buffers), 1)

    def test_partial_copy_failure_still_records_completion(self):
        self.manager.slots = torch.zeros(2, dtype=torch.int64)
        target = torch.zeros((2, 2), dtype=torch.int64)
        target.copy_ = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("injected copy failure")
        )
        self.manager.page_tables = {3: target}
        with self.assertRaisesRegex(RuntimeError, "copy failure"):
            self.manager._upload_metadata((1, 2), {3: (10, 20, 30, 40)})
        self.assertEqual(self.manager._host_buffers[0][1].records, 1)
        self.assertFalse(self.manager._metadata_poisoned)
        self.assertIsNone(self.manager._last_slots)

    def test_record_failure_retains_sources_and_rejects_further_reuse(self):
        self.manager.slots = torch.zeros(2, dtype=torch.int64)
        item = self.manager._metadata_buffer(2)
        item[1].done = item[1].fail_record = True
        with self.assertRaisesRegex(RuntimeError, "Event record failure"):
            self.manager._upload_metadata((1, 2), {})
        with self.assertRaisesRegex(RuntimeError, "completion is unconfirmed"):
            self.manager._metadata_buffer(2)
        self.assertEqual(len(self.manager._host_buffers), 1)

    def test_successful_upload_uses_exact_current_metadata(self):
        self.manager.slots = torch.zeros(2, dtype=torch.int64)
        self.manager.page_tables = {3: torch.zeros((2, 2), dtype=torch.int64)}
        self.manager._upload_metadata((1, -1), {3: (10, 20, 0, 0)})
        self.assertEqual(self.manager.slots.tolist(), [1, -1])
        self.assertEqual(self.manager.page_tables[3].tolist(), [[10, 20], [0, 0]])
        self.assertEqual(self.manager._host_buffers[0][1].records, 1)

    def test_poisoned_upload_cannot_skip_checks_via_a_cached_signature(self):
        self.manager._metadata_poisoned = True
        with self.assertRaisesRegex(RuntimeError, "completion is unconfirmed"):
            self.manager.upload(None)

    def test_failed_new_signature_forces_reupload_of_the_old_signature(self):
        self.manager.slots = torch.tensor([1, 2], dtype=torch.int64)
        target = torch.tensor([[10, 11], [20, 21]], dtype=torch.int64)
        self.manager.page_tables = {3: target}
        self.manager._last_slots = ((1, 2), ((3, (10, 11, 20, 21)),))
        self.manager.pool_owners.validate = lambda runtime: None

        def bindings(values):
            return SimpleNamespace(
                readers=[
                    SimpleNamespace(
                        _addresses=lambda keys, write, value=value: [
                            value * 10,
                            value * 10 + 1,
                        ]
                    )
                    for value in values
                ]
            )

        runtime = SimpleNamespace(
            _matrix_step=SimpleNamespace(bindings=bindings),
            _matrix_adapters={3: SimpleNamespace(_keys=(0, 1))},
        )
        native_copy = target.copy_
        target.copy_ = lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("injected copy failure")
        )
        with (
            patch(
                "memt_stack.inference.runtime.execution.memory_graph.torch.cuda.current_stream",
                return_value="stream",
            ),
            patch(
                "memt_stack.inference.runtime.execution.memory_graph.replay_slots",
                return_value=(3, 4),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "copy failure"):
                self.manager.upload(runtime)
        self.assertIsNone(self.manager._last_slots)
        self.assertEqual(self.manager.slots.tolist(), [3, 4])
        target.copy_ = native_copy
        with (
            patch(
                "memt_stack.inference.runtime.execution.memory_graph.torch.cuda.current_stream",
                return_value="stream",
            ),
            patch(
                "memt_stack.inference.runtime.execution.memory_graph.replay_slots",
                return_value=(1, 2),
            ),
        ):
            self.manager.upload(runtime)
        self.assertEqual(self.manager.slots.tolist(), [1, 2])
        self.assertEqual(target.tolist(), [[10, 11], [20, 21]])
        self.assertEqual(self.manager.uploads, 1)
