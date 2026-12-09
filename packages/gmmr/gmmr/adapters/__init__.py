"""Adapter SPI (Experimental).

Adapter-facing contracts for managed matrix algorithms. Dynamic update
contracts are experimental and share the internal planner's value types.
"""

from .contract import (
    DecompositionPolicy, MemoryAdapter, MemoryContract, MemoryDescriptor,
    NumericalPolicy, OperatorDescriptor, ResourceProfile,
)
from .conformance import (
    ConformanceCheck, ConformanceReport, run_conformance,
)
from .reference import ReferenceAdapter
from .update import UpdateOperator, UpdateExecutionOptions, build_update_operator
from .registry import ENTRY_POINT_GROUP, AdapterInfo, load, registry
from ..planning.update_compiler import UpdateSpec, PageTransition
from ..execution.page_output_plan import BoundSource, ReadRegion, PageOutputDecomposition, PageTilePlan
from ..planning.tile_scratch import TileScratch


__all__ = [
    "MemoryDescriptor", "NumericalPolicy", "ResourceProfile",
    "OperatorDescriptor", "DecompositionPolicy", "MemoryContract",
    "MemoryAdapter", "AdapterInfo", "ENTRY_POINT_GROUP", "load", "registry",
    "ConformanceCheck", "ConformanceReport", "run_conformance",
    "ReferenceAdapter", "UpdateOperator", "UpdateExecutionOptions",
    "build_update_operator", "UpdateSpec", "PageTransition", "BoundSource",
    "ReadRegion", "PageOutputDecomposition", "PageTilePlan", "TileScratch", "UpdateResult",
]


def __getattr__(name):
    # Keep result import lazy: update_runtime itself imports the adapter SPI.
    if name == "UpdateResult":
        from ..planning.update_runtime import UpdateResult
        return UpdateResult
    raise AttributeError(name)
