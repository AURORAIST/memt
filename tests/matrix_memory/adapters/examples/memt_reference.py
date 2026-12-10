"""Minimal MemT-shaped adapter example.

This file is an example, not a MemT implementation. It shows the smallest
adapter that satisfies the SPI: declare a stacked (layers*heads, seq, dim)
matrix, expose a copy operator and reuse the core map executor.
"""

from __future__ import annotations

import numpy as np

from memt_stack.matrix_memory.adapters.contract import (
    MemoryDescriptor,
    NumericalPolicy,
    OperatorDescriptor,
    ResourceProfile,
)
from memt_stack.matrix_memory.execution.streaming import AffineOperation


class StackedTilePolicy:
    """Tile one (heads, seq, dim) slab at a time."""

    def tile_shape(self, descriptor, budget):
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


class CopySlab:
    workspace_bytes = 0
    name = "memt.read"

    def process_tile(self, inputs, output, workspace, tile, stream):
        output[...] = inputs[0]


class MemTContract:
    """State mapping: stacked ``(layers*heads, seq, dim)`` memory."""

    def __init__(self):
        self._operators = (
            OperatorDescriptor(
                name="memt.read",
                kind="map",
                input_count=1,
                factory=CopySlab,
                decomposition=StackedTilePolicy(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda shape: 0, 1 << 20),
                reference=lambda inputs: np.array(inputs[0], copy=True),
            ),
            OperatorDescriptor(
                name="memt.bias",
                kind="map",
                input_count=1,
                factory=lambda: AffineOperation(1.0, 1.0),
                decomposition=StackedTilePolicy(),
                numerical=NumericalPolicy(compute_dtype="float64", rtol=1e-6, atol=1e-6),
                resource=ResourceProfile(lambda shape: 0, 1 << 20),
                reference=lambda inputs: np.asarray(inputs[0]) + 1.0,
            ),
        )

    def describe(self, handle):
        descriptor = handle.descriptor()
        return MemoryDescriptor(
            name="memt.stacked-memory",
            dtype=descriptor.dtype,
            shape=tuple(descriptor.shape),
            page_shape_candidates=(tuple(descriptor.page_shape),),
            update_modes=frozenset({"overwrite", "region", "sparse"}),
        )

    def operators(self):
        return self._operators


class MemTAdapter:
    name = "memt-reference"
    version = "0.1"

    def open(self, handle):
        return MemTContract()

    def close(self):
        return None


def build_adapter():
    return MemTAdapter()


def main():  # pragma: no cover - example entry
    from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Runtime

    adapter = build_adapter()
    descriptor = MatrixDescriptor(
        "float32",
        (2, 4, 4),
        (1, 4, 4),
        LayoutDescriptor("logical-c-order", (0, 1, 2), 0),
    )
    data = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    with Runtime.open(device="cpu") as runtime:
        handle = runtime.create_matrix(descriptor, data)
        contract = adapter.open(handle)
        operator = contract.operators()[1]
        result = runtime.map(operator.build(), handle)
        expected = data + 1.0
        np.testing.assert_allclose(result.handle.read(), expected, rtol=1e-6)
        print("memt reference adapter map OK", result.report.tiles_processed, "tiles")
    adapter.close()


if __name__ == "__main__":  # pragma: no cover - example entry
    main()
