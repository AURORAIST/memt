"""Deterministic independent Page workloads; no device allocations here."""
from dataclasses import dataclass

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor
from memt_stack.matrix_memory.core.region import Region
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion

PATTERNS = ("cyclic", "grouped", "unique", "capacity-fit", "scale")


@dataclass(frozen=True)
class Workload:
    pattern: str = "cyclic"
    page_bytes: int = 1 << 20
    tiles: int = 64
    ready_window: int = 8
    pool_override: int | None = None

    def __post_init__(self):
        if self.pattern not in PATTERNS:
            raise ValueError("unknown workload")
        if (type(self.page_bytes) is not int or self.page_bytes < 256
                or self.page_bytes % 256):
            raise ValueError("page_bytes must be a positive multiple of 256")
        if type(self.tiles) is not int or self.tiles < 4 or self.tiles % 4:
            raise ValueError("tiles must be a positive multiple of four")
        if type(self.ready_window) is not int or self.ready_window < 1:
            raise ValueError("ready_window must be positive")

        if self.pool_override is not None and (
                type(self.pool_override) is not int or self.pool_override < 4 * self.page_bytes + 1024):
            raise ValueError("pool override must accommodate two aligned input/output pairs")
        if self.pattern == "scale" and (
                self.page_bytes != 256 * 1024 or self.tiles != 16384
                or self.pool_override != 1 << 30):
            raise ValueError("scale requires 256 KiB Pages, 16384 Tiles and 1 GiB pool")

    @property
    def elements(self):
        return self.page_bytes // 4

    @property
    def source_pages(self):
        return self.tiles if self.pattern in ("unique", "scale") else 4

    @property
    def trace(self):
        if self.pattern in ("unique", "scale"):
            return tuple(range(self.tiles))
        if self.pattern == "grouped":
            return tuple(i // (self.tiles // 4) for i in range(self.tiles))
        return tuple(i % 4 for i in range(self.tiles))

    @property
    def pool_bytes(self):
        if self.pool_override is not None:
            return self.pool_override
        # Conservative two-slot admission includes four alignment paddings
        # of at most 255 bytes. Keep both serial and pipeline budgets equal.
        return (6 if self.pattern == "capacity-fit" else 4) * self.page_bytes + 1024

    @property
    def residency_bytes(self):
        if self.pool_override is not None:
            return self.pool_bytes - 2 * self.page_bytes
        return (4 if self.pattern == "capacity-fit" else 3) * self.page_bytes

    def descriptor(self, pages):
        if self.pattern == "scale":
            if pages != 16384:
                raise ValueError("scale descriptor requires all Pages")
            return MatrixDescriptor("float32", (32768, 32768), (256, 256),
                                    LayoutDescriptor("vabp-benchmark", (0, 1), 0))
        return MatrixDescriptor(
            "float32", (pages * self.elements,), (self.elements,),
            LayoutDescriptor("vabp-benchmark", (0,), 0),
        )


def page_index(workload, region):
    if workload.pattern == "scale":
        return (region.starts[0] // 256) * 128 + region.starts[1] // 256
    return region.starts[0] // workload.elements


def page_region(workload, index):
    if workload.pattern == "scale":
        row, col = divmod(index, 128)
        return Region((row * 256, col * 256), ((row + 1) * 256, (col + 1) * 256))
    start = index * workload.elements
    return Region((start,), (start + workload.elements,))


def page_value(region, index):
    # Distinct values within and between Pages; exact float32 integer arithmetic.
    values = np.arange(np.prod(region.shape), dtype=np.float32).reshape(region.shape)
    values %= 251
    values += index
    return values


def source_chunks(workload):
    for index in range(workload.source_pages):
        region = page_region(workload, index)
        yield region, page_value(region, index)


def verify_output(handle, workload):
    seen = set()
    trace = workload.trace
    with handle.snapshot() as snapshot:
        for region, payload in handle.iter_pages(snapshot=snapshot):
            index = page_index(workload, region)
            if (index < 0 or index >= workload.tiles or index in seen
                    or region != page_region(workload, index)):
                raise RuntimeError("invalid or duplicate output Page")
            expected = page_value(region, trace[index])
            if workload.pattern == "scale":
                expected *= 2
                expected += 1
            np.testing.assert_array_equal(payload, expected)
            seen.add(index)
    if len(seen) != workload.tiles:
        raise RuntimeError("missing output Pages")
    return len(seen)


class TracePolicy:
    """Each output Page is independent and reads exactly one frozen input Page."""

    def __init__(self, workload):
        self.workload = workload
        self.trace = workload.trace

    def validate_output(self, descriptor):
        if descriptor != self.workload.descriptor(self.workload.tiles):
            raise ValueError("unexpected output descriptor")

    def read_regions(self, output):
        index = page_index(self.workload, output)
        return (ReadRegion(0, page_region(self.workload, self.trace[index])),)

    def workspace_bytes(self, output):
        return 0
