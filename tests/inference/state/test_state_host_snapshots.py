"""Snapshot format stays identical for Host-only, clean and dirty logical states."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from memt_stack.inference.protocol import SNAPSHOT_FORMAT, SessionError
from memt_stack.inference.runtime.server.control import WorkerControl
from tests.inference.fixtures.state_lifecycle_fixtures import HostLifecycleTestCase


class HostSnapshotTests(HostLifecycleTestCase):
    def setUp(self):
        super().setUp()
        self.create("a", 3)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.environment = patch.dict(
            "os.environ",
            {
                "MEMT_MEMORY_ENCODING": "test",
                "MEMT_HF_SNAPSHOT_IDENTITY": "identity",
                "MEMT_STATE_DIRECTORY": self.temporary.name,
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.control = WorkerControl(
            SimpleNamespace(
                tp_worker=SimpleNamespace(
                    model_runner=SimpleNamespace(
                        model=SimpleNamespace(memt_runtime=self.runtime)
                    )
                ),
                ps=SimpleNamespace(attn_tp_rank=0),
            )
        )

    def envelope(self, file="state.safetensors", *, transaction=None):
        result = dict(session="a", file=file, encoding="test")
        if transaction is not None:
            result["transaction"] = transaction
        return result

    def test_host_only_export_never_loads_gpu_and_import_invalidates_old_gpu(self):
        with patch.object(
            self.runtime.residency,
            "acquire",
            side_effect=AssertionError("unexpected GPU load"),
        ):
            self.control._export(self.envelope())
        self.assertEqual(self.gpu.free_slots, 2)
        self.sessions.begin("a", "t")
        self.forward(["a"], commit=True)
        candidate = self.sessions.transactions["a"].candidate
        record = self.registry.resolve(candidate)
        old_version = record.content_version
        self.control._import(self.envelope(transaction="t"))
        self.assertEqual(record.host_version, old_version + 1)
        self.assertNotEqual(record.gpu_version, record.content_version)
        self.sessions.publish("a", "t")
        for output in self.forward(["a"]).values():
            self.assertTrue(torch.all(output == 4))

    def test_dirty_gpu_snapshot_reads_latest_payload_without_changing_versions(self):
        self.sessions.begin("a", "t")
        self.forward(["a"], commit=True)
        record = self.registry.resolve(self.sessions.transactions["a"].candidate)
        versions = record.content_version, record.host_version, record.gpu_version
        self.control._export(self.envelope(transaction="t"))
        self.assertEqual(
            (record.content_version, record.host_version, record.gpu_version), versions
        )
        tensors = load_file(str(Path(self.temporary.name) / "state.safetensors"))
        self.assertTrue(all(torch.all(tensor == 5) for tensor in tensors.values()))

    def test_invalid_host_import_leaves_all_metadata_and_payload_unchanged(self):
        self.sessions.begin("a", "t")
        record = self.registry.resolve(self.sessions.transactions["a"].candidate)
        old = record.content_version, record.host_version, record.operation_sequence
        published = self.registry.resolve(self.sessions.sessions["a"])
        published_payload = {
            layer: data[published.host_slot.slot_id].clone()
            for layer, data in self.host.storage.items()
        }
        for invalid in (
            torch.zeros(1),
            torch.full((1, 1, 2, 2), float("inf")),
            torch.ones(1, 1, 2, 2, dtype=torch.float16),
        ):
            tensors = {
                f"memory.{layer}": invalid.clone() for layer in self.host.storage
            }
            save_file(
                tensors,
                str(Path(self.temporary.name) / "invalid.safetensors"),
                metadata={"format": SNAPSHOT_FORMAT, "identity": "identity"},
            )
            with self.assertRaises(ValueError):
                self.control._import(
                    self.envelope("invalid.safetensors", transaction="t")
                )
            self.assertEqual(
                (
                    record.content_version,
                    record.host_version,
                    record.operation_sequence,
                ),
                old,
            )
            self.assertIsNone(record.pending)
            self.assertTrue(record.destination)
            # The published payload is never a write target.
            for layer, payload in published_payload.items():
                torch.testing.assert_close(
                    self.host.storage[layer][published.host_slot.slot_id], payload
                )

    def test_partial_host_import_poison_is_confined_to_candidate(self):
        self.control._export(self.envelope())
        published = self.sessions.sessions["a"]
        self.sessions.begin("a", "t")
        candidate = self.sessions.transactions["a"].candidate
        original = torch.Tensor.copy_
        calls = []

        def copy(tensor, source, *args, **kwargs):
            calls.append(tensor.shape)
            if len(calls) == 2:
                raise RuntimeError("partial Host import")
            return original(tensor, source, *args, **kwargs)

        with patch.object(torch.Tensor, "copy_", new=copy):
            with self.assertRaisesRegex(SessionError, "partial Host import"):
                self.control._import(self.envelope(transaction="t"))
            self.assertEqual(len(calls), 2)
        self.assertTrue(self.registry.inspect(candidate).poisoned)
        self.assertIsNone(self.registry.inspect(candidate).host_version)
        self.assertFalse(self.registry.resolve(published).poisoned)
        with self.assertRaises(SessionError):
            self.sessions.publish("a", "t")
        self.sessions.abort("a", "t")
        self.sessions.begin("a", "u")
        self.control._import(self.envelope(transaction="u"))
        self.sessions.publish("a", "u")

    def test_empty_snapshot_clears_host_state_without_gpu_allocation(self):
        self.sessions.reset("a")
        self.control._export(self.envelope())
        self.sessions.begin("a", "t")
        self.control._import(self.envelope(transaction="t"))
        candidate = self.registry.resolve(self.sessions.transactions["a"].candidate)
        self.assertFalse(candidate.has_memory)
        self.assertIsNone(candidate.gpu_slot)
        self.assertEqual(self.gpu.free_slots, 2)
