"""Exercise the real GMMR binding through MemTMatrixAdapter (reference path)."""

import unittest
from types import SimpleNamespace

import torch

try:
    import memt_stack.matrix_memory as gmmr
except ModuleNotFoundError as error:
    if error.name != "memt_stack.matrix_memory":
        raise
    gmmr = None

from memt_stack.inference.models.common.matrix_adapter import MemTMatrixAdapter, NativeRequest
from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
from memt_stack.inference.runtime.matrix.matrix_memory_backend import GMMRMemoryStatePool
from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
from memt_stack.inference.runtime.state.geometry import StateGeometry


class ReferenceBlock:
    """Deterministic algebra fixture, not the production CUDA model."""

    def packed_query_pages(self, *args, **kwargs):
        raise AssertionError("External bindings must never select page pointers")

    packed_commit_pages = packed_query_pages

    def packed(self, hidden, states, *, lengths, commit, write_states):
        assert states is write_states
        residual = []
        final = []
        offset = 0
        for index, length in enumerate(lengths):
            sample = hidden[offset : offset + length]
            residual.append(sample + states[index].mean().to(hidden.dtype))
            final.append(write_states[index] + sample.float().sum())
            offset += length
        return torch.cat(residual), torch.stack(final) if commit else None


@unittest.skipIf(gmmr is None, "GMMR optional dependency not installed")
class GMMRAdapterTests(unittest.TestCase):
    def setUp(self):
        self.runtime = gmmr.Runtime.open(device="cpu")
        self.addCleanup(self.runtime.close)
        descriptors = (
            MatrixDescriptor("layer.0.head.0", (2, 2), (2, 2)),
            MatrixDescriptor("layer.1.head.0", (2, 2), (2, 2)),
        )
        compat = CompatibilityDescriptor("test", "fp32", "reference")
        self.contract = MemoryContract(descriptors, compat)
        self.backend = GMMRMemoryStatePool(
            self.runtime,
            self.contract,
            {0: (descriptors[0].matrix_id,), 1: (descriptors[1].matrix_id,)},
            page_bytes=16,
        )
        self.addCleanup(self.drop_all)
        for key in (0, 1, 2):
            self.backend.create(key)
            self.backend.set_version(key, 0)
        for layer, value in enumerate((3.0, 7.0)):
            self.backend.write(0, layer, torch.full((1, 1, 2, 2), value))
        self.backend.set_version(0, 1)
        self.pool = SimpleNamespace(
            geometry=StateGeometry(
                {
                    0: (1, 1, 2, 2),
                    1: (1, 1, 2, 2),
                }
            )
        )
        self.block = ReferenceBlock()
        self.adapters = [
            MemTMatrixAdapter(
                self.pool,
                layer,
                self.block,
                contract=MemoryContract((descriptor,), compat),
            )
            for layer, descriptor in enumerate(descriptors)
        ]
        self.regions = tuple(d.region for d in descriptors)

    def drop_all(self):
        for key in self.backend.object_ids:
            self.backend.drop(key)
        self.backend.collect()

    def query(self, slot, layer=0):
        with self.backend.step(AccessPlan(self.regions)) as step:
            step.add_reader(slot)
            request = NativeRequest(torch.ones(1, 2), (1,), False)
            residual, final = self.adapters[layer].execute(step.bindings((slot,)), request)
            self.assertIsNone(final)
            return residual

    def test_query_matches_dense_and_masks_padding(self):
        hidden = torch.ones(3, 2)
        with self.backend.step(AccessPlan(self.regions)) as step:
            step.add_reader(0)
            binding = step.bindings((0, -1))
            residual, final = self.adapters[0].execute(
                binding, NativeRequest(hidden, (2, 1), False)
            )
            state = torch.tensor([3.0, 0.0]).view(2, 1, 1, 1).expand(2, 1, 2, 2)
            expected, _ = self.block.packed(
                hidden, state, lengths=(2, 1), commit=False, write_states=state
            )
            expected[-1].zero_()
            torch.testing.assert_close(residual, expected, rtol=0, atol=0)
            self.assertIsNone(final)
            step.commit()

    def _commit(self, device):
        hidden = torch.ones(2, 2, device=device)
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer(0, 1, UpdatePlan(self.regions))
            bindings = step.bindings((0,), (1,))
            for layer, initial in enumerate((3.0, 7.0)):
                expected_state = torch.full((1, 1, 2, 2), initial, device=device)
                expected, _ = self.block.packed(
                    hidden,
                    expected_state,
                    lengths=(2,),
                    commit=True,
                    write_states=expected_state,
                )
                residual, final = self.adapters[layer].execute(
                    bindings, NativeRequest(hidden, (2,), True)
                )
                torch.testing.assert_close(residual, expected, rtol=0, atol=0)
                self.assertIsNone(final)
                # Payload is still private until the complete step commits.
                torch.testing.assert_close(self.query(1, layer), torch.ones(1, 2))
            step.commit()
            self.backend.set_version(1, 2)
        for layer, initial in enumerate((3.0, 7.0)):
            torch.testing.assert_close(self.query(0, layer), torch.full((1, 2), initial + 1))
            torch.testing.assert_close(self.query(1, layer), torch.full((1, 2), initial + 5))

    def test_cpu_reference_commit(self):
        self._commit("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires CUDA")
    def test_cuda_reference_staging(self):
        self._commit("cuda")

    def test_failed_layer_cannot_publish_even_with_full_coverage(self):
        hidden = torch.ones(1, 2)
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer(0, 1, UpdatePlan(self.regions))
            bindings = step.bindings((0,), (1,))
            for adapter in self.adapters:
                adapter.execute(bindings, NativeRequest(hidden, (1,), True))
            with self.assertRaisesRegex(ValueError, "sample lengths"):
                self.adapters[0].execute(bindings, NativeRequest(hidden, (2,), True))
            with self.assertRaisesRegex(RuntimeError, "no longer active"):
                step.commit()
        torch.testing.assert_close(self.query(1), torch.ones(1, 2))

    def test_wrong_source_and_duplicate_writer_rejected(self):
        hidden = torch.ones(2, 2)
        with self.backend.step(AccessPlan(self.regions, self.regions)) as step:
            step.add_writer(0, 1, UpdatePlan(self.regions))
            step.add_reader(2)
            with self.assertRaisesRegex(ValueError, "pinned source"):
                step.bindings((2,), (1,))
            bindings = step.bindings((0, 0), (1, 1))
            with self.assertRaisesRegex(ValueError, "Duplicate external candidate"):
                self.adapters[0].execute(bindings, NativeRequest(hidden, (1, 1), True))
        torch.testing.assert_close(self.query(1), torch.ones(1, 2))


if __name__ == "__main__":
    unittest.main()
