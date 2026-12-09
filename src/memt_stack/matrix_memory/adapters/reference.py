"""Minimal NumPy reference adapter used to validate the SPI itself."""

from __future__ import annotations

import numpy as np

from ..execution.streaming import AffineOperation, SumReducer
from .contract import (
    MemoryDescriptor,
    NumericalPolicy,
    OperatorDescriptor,
    ResourceProfile,
)


class CopyOperation:
    """Per-Tile identity copy into the provided output view."""

    workspace_bytes = 0
    name = "reference.copy"

    def process_tile(self, inputs, output, workspace, tile, stream):
        output[...] = inputs[0]


class PageAlignedPolicy:
    """Use the declared Page shape, shrinking it when the pool is smaller."""

    def tile_shape(self, descriptor: MemoryDescriptor, budget):
        page = tuple(descriptor.page_shape_candidates[0])
        limit = getattr(budget, "device_bytes", None)
        if not limit:
            return page
        itemsize = np.dtype(descriptor.dtype).itemsize
        while int(np.prod(page)) * itemsize * 3 > limit and any(dim > 1 for dim in page):
            page = tuple(max(1, dim // 2) for dim in page)
        return page

    def dependencies(self, tile):
        return ()


class ReferenceContract:
    """Operators implemented only with NumPy, used by the conformance suite."""

    def __init__(self):
        self._operators = (
            OperatorDescriptor(
                name="reference.copy",
                kind="map",
                input_count=1,
                factory=CopyOperation,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda shape: 0, 1 << 20),
                reference=lambda inputs: np.array(inputs[0], copy=True),
            ),
            OperatorDescriptor(
                name="reference.affine",
                kind="map",
                input_count=1,
                factory=lambda: AffineOperation(2.0, 1.0),
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(compute_dtype="float64", rtol=1e-6, atol=1e-6),
                resource=ResourceProfile(lambda shape: 0, 1 << 20),
                reference=lambda inputs: 2.0 * np.asarray(inputs[0]) + 1.0,
            ),
            OperatorDescriptor(
                name="reference.sum",
                kind="reduce",
                input_count=1,
                factory=SumReducer,
                decomposition=PageAlignedPolicy(),
                numerical=NumericalPolicy(accumulate_dtype="float64", rtol=1e-9, atol=1e-9),
                resource=ResourceProfile(lambda shape: 0, 1 << 20),
                reference=lambda inputs: float(
                    np.sum(np.asarray(inputs[0]), dtype=np.float64)
                ),
            ),
        )

    def describe(self, handle) -> MemoryDescriptor:
        descriptor = handle.descriptor()
        page = tuple(descriptor.page_shape)
        halved = tuple(max(1, dim // 2) for dim in page)
        candidates = (page,) if halved == page else (page, halved)
        return MemoryDescriptor(
            name="reference.matrix",
            dtype=descriptor.dtype,
            shape=tuple(descriptor.shape),
            page_shape_candidates=candidates,
            update_modes=frozenset({"overwrite", "append", "region", "sparse", "resize"}),
        )

    def operators(self):
        return self._operators


class ReferenceAdapter:
    """Entry point target for ``memt_stack.matrix_memory.adapters.reference:ReferenceAdapter``."""

    name = "reference"
    version = "1.0"

    def __init__(self):
        self._contract = ReferenceContract()

    def open(self, handle) -> ReferenceContract:
        return self._contract

    def close(self) -> None:
        return None
