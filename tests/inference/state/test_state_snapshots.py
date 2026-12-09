"""Published and candidate snapshots through logical handle resolution."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.server.control import WorkerControl
from memt_stack.inference.runtime.state.snapshot import import_state
from tests.inference.fixtures.state_fixtures import execution_pool as pool


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.runtime = MemoryRuntime(pool())
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model=SimpleNamespace(memt_runtime=self.runtime)
                )
            ),
            ps=SimpleNamespace(attn_tp_rank=0),
        )
        self.control = WorkerControl(scheduler)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = patch.dict(
            "os.environ",
            {
                "MEMT_MEMORY_ENCODING": "test",
                "MEMT_HF_SNAPSHOT_IDENTITY": "identity",
                "MEMT_STATE_DIRECTORY": self.temp.name,
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def envelope(self, name="state.safetensors", *, transaction=None):
        result = dict(session="a", file=name, encoding="test")
        if transaction is not None:
            result["transaction"] = transaction
        return result

    def test_candidate_export_import_then_publish(self):
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        state = self.sessions.states.resolve(candidate)
        for layer in self.runtime.pool.storage:
            self.runtime.pool.write_layer(
                state.physical.slot_id,
                layer,
                torch.full(self.runtime.pool.geometry.layer_shapes[layer], 17.0),
            )
        self.sessions.states.mark_commit_applied(candidate)
        self.control._export(self.envelope(transaction="t"))
        self.sessions.abort("a", "t")
        self.sessions.begin("a", "u")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        state = self.sessions.states.resolve(candidate)
        self.control._import(self.envelope(transaction="u"))
        self.assertEqual(state.content_version, 1)
        self.assertTrue(state.has_memory)
        self.assertFalse(self.sessions.status("a")["has_memory"])
        self.sessions.publish("a", "u")
        self.control._export(self.envelope("published.safetensors"))
        original = load_file(str(Path(self.temp.name) / "state.safetensors"))
        restored = load_file(str(Path(self.temp.name) / "published.safetensors"))
        for name in original:
            torch.testing.assert_close(original[name], restored[name], rtol=0, atol=0)

    def test_import_into_a_logical_empty_published_session(self):
        # Restoring into a freshly created session must materialize its slot.
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        state = self.sessions.states.resolve(candidate)
        for layer in self.runtime.pool.storage:
            self.runtime.pool.write_layer(
                state.physical.slot_id,
                layer,
                torch.full(self.runtime.pool.geometry.layer_shapes[layer], 17.0),
            )
        self.sessions.states.mark_commit_applied(candidate)
        self.sessions.fence("a")
        self.sessions.publish("a", "t")
        self.control._export(self.envelope("source.safetensors"))
        self.sessions.create("b")
        target = self.sessions.sessions["b"]
        self.assertIsNone(self.sessions.states.inspect(target).gpu_slot)
        import_state(
            self.sessions.states,
            target,
            "source.safetensors",
            **self.control._snapshot_options(self.envelope()),
        )
        record = self.sessions.states.resolve(target)
        self.assertTrue(record.has_memory)
        self.assertEqual(record.content_version, 1)
        for layer in self.runtime.pool.storage:
            self.assertTrue(
                torch.all(
                    self.runtime.pool.read_layer(record.physical.slot_id, layer) == 17
                )
            )

    def test_empty_import_and_invalid_snapshots(self):
        self.control._export(self.envelope("empty.safetensors"))
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        state = self.sessions.states.resolve(candidate)
        self.sessions.states.mark_commit_applied(candidate)
        self.control._import(self.envelope("empty.safetensors", transaction="t"))
        self.assertFalse(state.has_memory)
        self.assertEqual(state.content_version, 2)
        for metadata, tensors in (
            ({"format": "wrong", "identity": "identity"}, {}),
            (None, {"wrong": torch.zeros(1)}),
        ):
            save_file(
                tensors,
                str(Path(self.temp.name) / "bad.safetensors"),
                metadata=metadata,
            )
            with self.assertRaises(ValueError):
                self.control._import(self.envelope("bad.safetensors", transaction="t"))
            self.assertEqual(state.content_version, 2)

    def test_snapshot_access_guards(self):
        with self.assertRaises(SessionError):
            self.control._import(self.envelope())
        self.sessions.begin("a", "t")
        with self.assertRaises(SessionError):
            self.control._export(self.envelope())
        self.sessions.prepare("memt|a|query|q")
        with self.assertRaises(SessionError):
            self.control._export(self.envelope(transaction="t"))

    def test_invalid_payloads_leave_candidate_content_and_version_intact(self):
        from memt_stack.inference.protocol import SNAPSHOT_FORMAT

        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        record = self.sessions.states.resolve(candidate)
        valid = {
            f"memory.{layer}": torch.ones(storage.shape[1:])
            for layer, storage in self.runtime.pool.storage.items()
        }
        cases = [
            {"memory.2": valid["memory.2"]},
            {**valid, "memory.5": torch.ones(1)},
            {key: value.to(torch.float16) for key, value in valid.items()},
            {**valid, "memory.5": torch.full_like(valid["memory.5"], float("nan"))},
        ]
        for tensors in cases:
            save_file(
                tensors,
                str(Path(self.temp.name) / "invalid.safetensors"),
                metadata={"format": SNAPSHOT_FORMAT, "identity": "identity"},
            )
            with self.assertRaises(ValueError):
                self.control._import(
                    self.envelope("invalid.safetensors", transaction="t")
                )
            self.assertEqual(record.content_version, 0)
            self.assertFalse(record.has_memory)
            for layer in self.runtime.pool.storage:
                self.assertEqual(
                    torch.count_nonzero(
                        self.runtime.pool.read_layer(record.physical.slot_id, layer)
                    ),
                    0,
                )
            self.assertIsNone(record.pending)
            self.assertEqual(record.operation_sequence, 0)
        save_file(
            valid,
            str(Path(self.temp.name) / "valid.safetensors"),
            metadata={"format": SNAPSHOT_FORMAT, "identity": "identity"},
        )
        self.control._import(self.envelope("valid.safetensors", transaction="t"))
        self.assertEqual((record.content_version, record.gpu_version), (1, 1))

    def test_actual_import_failure_poisons_candidate_and_can_be_aborted(self):
        from memt_stack.inference.protocol import SNAPSHOT_FORMAT

        tensors = {
            f"memory.{layer}": torch.full(storage.shape[1:], 17.0)
            for layer, storage in self.runtime.pool.storage.items()
        }
        save_file(
            tensors,
            str(Path(self.temp.name) / "valid.safetensors"),
            metadata={"format": SNAPSHOT_FORMAT, "identity": "identity"},
        )
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        self.sessions.states.materialize_destination(candidate)
        record = self.sessions.states.resolve(candidate)
        lease = record.physical
        original = self.runtime.pool.write_layer

        def fail_second(slot, layer, value, **options):
            if layer == 5:
                raise RuntimeError("injected import copy failure")
            return original(slot, layer, value, **options)

        with patch.object(self.runtime.pool, "write_layer", new=fail_second):
            with self.assertRaisesRegex(RuntimeError, "injected import"):
                self.control._import(
                    self.envelope("valid.safetensors", transaction="t")
                )
        self.assertTrue(record.poisoned)
        self.assertIsNone(record.gpu_version)
        self.assertEqual(record.content_version, 0)
        self.assertTrue(torch.all(self.runtime.pool.read_layer(lease.slot_id, 2) == 17))
        with self.assertRaises(SessionError):
            self.control._export(self.envelope(transaction="t"))
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        self.assertFalse(self.sessions.status("a")["has_memory"])
        self.sessions.abort("a", "t")
        self.sessions.begin("a", "u")
        self.control._import(self.envelope("valid.safetensors", transaction="u"))
        self.sessions.publish("a", "u")
        self.assertTrue(self.sessions.status("a")["has_memory"])

    def test_close_retry_uses_control_entrypoint_and_fences_old_incarnation(self):
        incarnation = self.sessions.incarnations["a"]
        envelope = dict(action="close", session="a", incarnation=incarnation)
        self.assertEqual(self.control.dispatch(envelope), {"status": "closed"})
        self.assertEqual(self.control.dispatch(envelope), {"status": "closed"})
        from memt_stack.inference.protocol import UnknownSessionError

        with self.assertRaises(UnknownSessionError):
            self.control.dispatch(
                dict(action="status", session="a", incarnation=incarnation)
            )
        self.sessions.create("a")
        with self.assertRaisesRegex(SessionError, "incarnation"):
            self.control.dispatch(envelope)
        self.assertIn("a", self.sessions.sessions)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pages required")
class PagedSnapshotTests(unittest.TestCase):
    def test_full_snapshot_clone_and_empty_import_match_contiguous_format(self):
        from memt_stack.inference.protocol import SNAPSHOT_FORMAT
        from memt_stack.inference.runtime.state.paged import PagedStatePool
        from memt_stack.inference.runtime.state.snapshot import export_state, import_state

        shapes = {2: (1, 2, 4, 4), 7: (1, 1, 3, 5)}
        runtime = MemoryRuntime(
            PagedStatePool(
                shapes,
                max_sessions_per_rank=2,
                max_inflight_commits_per_rank=1,
                device="cuda",
                page_slab_bytes=256,
            )
        )
        self.addCleanup(runtime.close)
        sessions = runtime.worker_sessions
        sessions.create("a")
        payload = {
            f"memory.{layer}": torch.randn(shape) for layer, shape in shapes.items()
        }
        with tempfile.TemporaryDirectory() as directory:
            save_file(
                payload,
                str(Path(directory) / "input.safetensors"),
                metadata={"format": SNAPSHOT_FORMAT, "identity": "paged"},
            )
            sessions.begin("a", "t")
            candidate = sessions.transactions["a"].candidate
            import_state(
                sessions.states,
                candidate,
                "input.safetensors",
                directory=directory,
                identity="paged",
            )
            sessions.publish("a", "t")
            export_state(
                sessions.states,
                sessions.sessions["a"],
                "output.safetensors",
                directory=directory,
                identity="paged",
            )
            observed = load_file(str(Path(directory) / "output.safetensors"))
            for key, value in payload.items():
                torch.testing.assert_close(observed[key], value, rtol=0, atol=0)
            sessions.create("b", source="a")
            a = sessions.states.resolve(sessions.sessions["a"]).physical
            b = sessions.states.resolve(sessions.sessions["b"]).physical
            for layer in shapes:
                torch.testing.assert_close(
                    runtime.pool.read_layer(a.slot_id, layer),
                    runtime.pool.read_layer(b.slot_id, layer),
                    rtol=0,
                    atol=0,
                )
                self.assertTrue(
                    set(runtime.pool.bundles[a.slot_id][layer]).isdisjoint(
                        runtime.pool.bundles[b.slot_id][layer]
                    )
                )
            sessions.reset("b")
            empty = sessions.sessions["b"]
            export_state(
                sessions.states,
                empty,
                "empty.safetensors",
                directory=directory,
                identity="paged",
            )
            self.assertEqual(load_file(str(Path(directory) / "empty.safetensors")), {})
            sessions.begin("b", "empty-import")
            import_state(
                sessions.states,
                sessions.transactions["b"].candidate,
                "empty.safetensors",
                directory=directory,
                identity="paged",
            )
            sessions.publish("b", "empty-import")
            self.assertFalse(sessions.status("b")["has_memory"])
