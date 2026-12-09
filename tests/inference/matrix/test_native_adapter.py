"""Contract translation delegates native execution without owning native pages."""

import subprocess
import sys
import unittest
from types import SimpleNamespace

import torch

from memt_stack.inference.models.common.matrix_adapter import (
    MemTMatrixAdapter,
    NativePageBindings,
    NativeRequest,
)
from memt_stack.inference.runtime.matrix.compatibility import Compatibility, ExactCompatibility
from memt_stack.inference.runtime.state.geometry import StateGeometry


class NativeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def packed_query_pages(self, hidden, pages, *, lengths):
        return hidden + self.weight, None

    def packed_commit_pages(self, hidden, pages, targets, *, lengths):
        targets.append(tuple(lengths))
        return hidden + self.weight, None


class NativeAdapterTests(unittest.TestCase):
    def pool(self):
        return SimpleNamespace(geometry=StateGeometry({3: (1, 2, 3, 5)}))

    def test_schema_and_query_commit_delegate_without_new_storage(self):
        block = NativeBlock()
        adapter = MemTMatrixAdapter(self.pool(), 3, block)
        self.assertEqual([d.shape for d in adapter.contract.matrices], [(3, 5), (3, 5)])
        hidden = torch.randn(2, 4)
        targets = []
        for commit in (False, True):
            output, final = adapter.execute(
                NativePageBindings(object(), targets),
                NativeRequest(hidden, (2,), commit),
            )
            torch.testing.assert_close(output, hidden + block.weight, rtol=0, atol=0)
            self.assertIsNone(final)
        self.assertEqual(targets, [(2,)])

    def test_changed_parameter_binding_is_rejected_before_kernel(self):
        block = NativeBlock()
        adapter = MemTMatrixAdapter(self.pool(), 3, block)
        with torch.no_grad():
            block.weight.add_(1)
        with self.assertRaisesRegex(RuntimeError, "parameters changed"):
            adapter.execute(
                NativePageBindings(None), NativeRequest(torch.ones(1, 4), (1,), False)
            )

    def test_inference_parameter_identity_does_not_prove_compatibility(self):
        with torch.inference_mode():
            adapter = MemTMatrixAdapter(self.pool(), 3, NativeBlock())
        descriptor = adapter.contract.compatibility
        self.assertEqual(
            ExactCompatibility().check(descriptor, descriptor).status,
            Compatibility.UNKNOWN,
        )

    def test_contract_import_does_not_load_tensor_or_model_backends(self):
        script = (
            "import sys; from memt_stack.inference.runtime.matrix.contract import MemoryContract; "
            'assert "torch" not in sys.modules; assert "sglang" not in sys.modules'
        )
        subprocess.run([sys.executable, "-c", script], check=True)
