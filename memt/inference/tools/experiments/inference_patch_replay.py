"""Replay patch boundaries through the inference SegmentManager invalidation path.

This is a CPU correctness adapter, not a GPU performance benchmark. It keeps a
real inference matrix root, drops it through InvalidationCoordinator, rebuilds
from the replay's authoritative NumPy state, and verifies exact readback.
"""

from __future__ import annotations

import numpy as np
import torch

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.invalidation import InvalidationCoordinator
from memt_stack.inference.runtime.matrix.ledger import Ledger
from memt_stack.inference.runtime.matrix.pages import PageManager


class InferencePatchReplay:
    """Own one inference-layer matrix root for a workload replay."""

    def __init__(self, initial_state: np.ndarray, *, page_side: int, max_pages: int, resource_ledger):
        if initial_state.dtype != np.float32 or initial_state.ndim != 2:
            raise ValueError("Inference patch replay requires a 2D FP32 matrix")
        if page_side < 1 or max_pages < 1:
            raise ValueError("page_side and max_pages must be positive")
        self.page_side = page_side
        self.resource_ledger = resource_ledger
        self.current_state = initial_state.copy()
        self.audit_ledger = Ledger()
        # PagePool rounds every physical page allocation to 256 bytes and adds
        # a small slot header. Two matrix capacities cover one active root or
        # one prepared rebuild root without relying on allocator overcommit.
        page_bytes = ((page_side * page_side * 4 + 255) // 256) * 256 + 8
        pool_capacity = 2 * max_pages
        pages = PageManager(
            {(page_side, page_side): pool_capacity},
            max_bytes=pool_capacity * page_bytes,
            ledger=self.audit_ledger,
        )
        self.runtime = MatrixRuntime(pages, ledger=self.audit_ledger)
        self.segments = self.runtime.segments
        self.object_id = "u53-inference-patch-replay"
        self.coordinator = InvalidationCoordinator(
            self.segments,
            ledger=self.audit_ledger,
            resource_ledger=resource_ledger,
        )
        initial_contract = self._contract(initial_state.shape)
        self.segments.create(
            self.object_id,
            initial_contract,
            {"matrix": torch.from_numpy(self.current_state.copy())},
        )
        self.coordinator.register(
            self.object_id,
            rebuild_source=lambda contract: {
                "matrix": torch.from_numpy(self.current_state.copy())
            },
        )
        self.invalidation_count = 0
        self.rebuild_count = 0
        self.generations = [self.segments.active[self.object_id].generation]

    def _contract(self, shape):
        return MemoryContract(
            (MatrixDescriptor("matrix", tuple(shape), (self.page_side, self.page_side)),),
            CompatibilityDescriptor(
                "dynamic-matrix",
                "dense-fp32-v1",
                "region-assignment-v1",
                (("algorithm", "coordinate-writes-v1"),),
            ),
        )

    def invalidate(self, state: np.ndarray, *, patch_id: str, model_version: str):
        self._set_state(state)
        result = self.coordinator.invalidate(
            self.object_id,
            "local",
            "workload_patch_boundary",
            require_rebuild=True,
            patch_id=patch_id,
            model_version=model_version,
        )
        if result.object_ids != (self.object_id,):
            raise AssertionError("Inference invalidation did not target the replay root")
        self.invalidation_count += 1

    def rebuild(self, state: np.ndarray, *, patch_id: str, model_version: str):
        self._set_state(state)
        root = self.coordinator.rebuild(
            self.object_id,
            self._contract(state.shape),
            patch_id=patch_id,
            model_version=model_version,
        )
        descriptor = root.descriptors["matrix"]
        actual = torch.empty(
            descriptor.shape, dtype=torch.float32, device=self.segments.pages.device
        )
        self.segments.read_into(root, descriptor.region, actual)
        if not np.array_equal(actual.cpu().numpy(), state):
            raise AssertionError("Inference invalidation rebuild readback mismatch")
        self.rebuild_count += 1
        self.generations.append(root.generation)
        return root.generation

    def _set_state(self, state):
        if state.dtype != np.float32 or state.ndim != 2:
            raise ValueError("Inference patch replay requires a 2D FP32 matrix")
        if state.shape[1] != self.page_side:
            raise ValueError("Replay matrix width must equal page_side")
        self.current_state = state.copy()

    def close(self):
        if self.object_id in self.segments.active:
            self.segments.drop(self.object_id)
        self.segments.pages.collect()
        if self.segments.pages.records:
            raise RuntimeError("Inference patch replay leaked physical pages")
