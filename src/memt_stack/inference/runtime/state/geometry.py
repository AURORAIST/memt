"""Immutable local layer geometry and exact FP32 capacity accounting."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

FP32_ITEMSIZE = 4


@dataclass(frozen=True)
class StateGeometry:
    layer_shapes: Mapping[int, tuple[int, ...]]

    def __post_init__(self):
        shapes = self.layer_shapes
        if (
            not isinstance(shapes, Mapping)
            or not shapes
            or any(
                type(layer) is not int
                or layer < 0
                or not isinstance(shape, (tuple, list))
                or not shape
                or any(type(size) is not int or size < 1 for size in shape)
                for layer, shape in shapes.items()
            )
        ):
            raise ValueError(
                "Each memory layer requires a nonnegative ID and positive state shape"
            )
        object.__setattr__(
            self,
            "layer_shapes",
            MappingProxyType({layer: tuple(shape) for layer, shape in shapes.items()}),
        )

    @property
    def state_bytes(self) -> int:
        return sum(prod(shape) * FP32_ITEMSIZE for shape in self.layer_shapes.values())


def state_bytes_per_session(layer_shapes: Mapping[int, tuple[int, ...]]) -> int:
    """Validate model-provided local state geometry and count its FP32 storage."""
    return StateGeometry(layer_shapes).state_bytes


def head_pages(layer_shapes):
    """Return the local full-head page count and aligned FP32 GPU footprint."""
    geometry = StateGeometry(layer_shapes)
    pages, payload, allocated = 0, 0, 0
    for shape in geometry.layer_shapes.values():
        if len(shape) != 4 or shape[0] != 1:
            raise ValueError("Paged state expects local layer shape [1,H,K,V]")
        _, heads, key, value = shape
        size = key * value * FP32_ITEMSIZE
        pages += heads
        payload += heads * size
        allocated += heads * ((size + 255) // 256 * 256)
    return pages, payload, allocated
