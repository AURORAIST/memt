"""Joint Page and tile-local Scratch admission (experimental)."""
from dataclasses import dataclass

import numpy as np

from ...errors import ResourceBudgetExceeded
from ...execution.compute_scope import ScratchLifetimePlan


@dataclass(frozen=True)
class TileScratch:
    """Opt-in named scratch, with phases local to each independent Tile."""

    specs: tuple
    lifetimes: tuple

    def __post_init__(self):
        object.__setattr__(self, "specs", tuple(self.specs))
        object.__setattr__(self, "lifetimes", tuple(self.lifetimes))
        if not self.specs:
            raise ValueError("TileScratch requires at least one scratch spec")
        ScratchLifetimePlan.build(self.specs, self.lifetimes, alignment=1)


@dataclass(frozen=True)
class TileScratchAdmission:
    arena_bytes: int
    scratch_upper_bytes: int
    page_upper_bytes: int
    joint_upper_bytes: int
    coordinates: tuple[tuple[int, ...], ...] | None = None


def _page_upper(tile, plan):
    """Worst-case padding for independent allocations around an existing arena."""
    alignment = plan.runtime.device_pool.alignment
    sizes = [(p.byte_length, np.dtype(p.dtype).alignment) for p in tile.input_pages]
    sizes += [(tile.output_bytes, np.dtype(plan.output.dtype).alignment),
              (tile.workspace_bytes, 1)]
    return sum(size + max(alignment, align) - 1 for size, align in sizes if size)


def preflight_tile_scratch(plan, scratch, *, coordinates=None):
    """Check selected Tiles without allocating scratch, uploading or staging Pages."""
    if not isinstance(scratch, TileScratch):
        raise TypeError("scratch must be TileScratch")
    pool = plan.runtime.device_pool
    if not pool.device.startswith("cuda") and any(s.dtype == "bfloat16" for s in scratch.specs):
        raise ValueError("BF16 scratch requires the CUDA backend")
    layout = ScratchLifetimePlan.build(scratch.specs, scratch.lifetimes, alignment=pool.alignment)
    scratch_upper = layout.arena_bytes + layout.alignment - 1
    selected_coordinates = (None if coordinates is None else
                            tuple(tuple(coordinate) for coordinate in coordinates))
    if selected_coordinates is not None and len(set(selected_coordinates)) != len(selected_coordinates):
        raise ValueError("Duplicate output coordinate in scratch admission")
    tiles = (plan.iter_tiles() if selected_coordinates is None
             else (plan.tile(coordinate) for coordinate in selected_coordinates))
    page_upper = max((_page_upper(tile, plan) for tile in tiles), default=0)
    joint = scratch_upper + page_upper
    if joint > pool.capacity_bytes:
        raise ResourceBudgetExceeded(
            f"Tile scratch and Page working set require {joint} pool bytes; capacity is {pool.capacity_bytes}")
    return TileScratchAdmission(
        layout.arena_bytes, scratch_upper, page_upper, joint, selected_coordinates
    )
