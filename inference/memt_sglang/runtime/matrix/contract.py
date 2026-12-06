"""Minimal typed boundary between matrix algorithms and their storage runtime."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Protocol, TypeVar, runtime_checkable

from memt_sglang.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_sglang.runtime.matrix.descriptor import MatrixDescriptor
from memt_sglang.runtime.matrix.plans import ExecutionMode, OperationPlan


@dataclass(frozen=True)
class MemoryContract:
    matrices: tuple[MatrixDescriptor, ...]
    compatibility: CompatibilityDescriptor
    modes: tuple[ExecutionMode, ...] = (ExecutionMode.FULL_WORKING_SET,)

    def __post_init__(self):
        object.__setattr__(self, "matrices", tuple(self.matrices))
        object.__setattr__(self, "modes", tuple(self.modes))
        if not self.matrices or len({x.matrix_id for x in self.matrices}) != len(
            self.matrices
        ):
            raise ValueError("Contracts require uniquely named matrices")
        if not self.modes or any(x not in tuple(ExecutionMode) for x in self.modes):
            raise ValueError("Invalid execution capabilities")

    @property
    def descriptors(self):
        return MappingProxyType({x.matrix_id: x for x in self.matrices})


Request = TypeVar("Request", contravariant=True)
Bindings = TypeVar("Bindings", contravariant=True)
Result = TypeVar("Result", covariant=True)


class ExecutionAdapter(Protocol[Request, Bindings, Result]):
    @property
    def contract(self) -> MemoryContract: ...

    def plan(
        self, descriptors: Mapping[str, MatrixDescriptor], request: Request
    ) -> OperationPlan: ...

    def execute(self, bindings: Bindings, request: Request) -> Result: ...

    def execute_stage(self, bindings: Bindings, request: Request, stage) -> None:
        """Optional per-stage entry point for ``ExecutionMode.TILED``.

        Adapters that declare ``TILED`` in their contract must implement this;
        the runtime calls it once per stage in dependency order with a
        window-scoped binding. Adapters that only support full working sets do
        not need it.
        """
        ...


@runtime_checkable
class MemoryStep(Protocol):
    """Lifecycle of one execution graph's pinned readers and candidate writers."""

    def add_reader(self, object_id, *, consumer=None, tenant_id=None) -> None: ...

    def add_writer(
        self, source, target, plan, *, consumer=None, owner=None, tenant_id=None
    ) -> None: ...

    def bindings(self, reads, writes=None) -> Any: ...

    def run_tiled(self, adapter, read_id, write_id, request) -> None: ...

    def commit(self, completion=None, *, fenced: bool = False) -> None: ...

    def close(self, completion=None) -> None: ...


@runtime_checkable
class MemoryStatePool(Protocol):
    """Minimal algorithm-agnostic contract for a versioned, bounded memory pool.

    This is the only kernel contract SGLang upstream integration depends on.
    The reference implementation is ``MatrixPoolBridge``
    (``runtime.matrix.pool``), which wraps ``MatrixRuntime`` over a physical
    ``PageManager``; physical backends (HBM paged pool, Host residency pool)
    plug in underneath. This module imports no tensor backend and no algorithm
    modules, so importing the contract never loads ``torch`` or ``sglang``.
    """

    @property
    def pages(self) -> Any: ...

    @property
    def contract(self) -> MemoryContract: ...

    def create(self, object_id) -> None: ...

    def drop(self, object_id) -> None: ...

    def collect(self) -> None: ...

    def set_version(self, object_id, version) -> None: ...

    def write(self, object_id, group, value, *, owner=None) -> None: ...

    def copy(self, source, destination, *, owner=None) -> None: ...

    def bundle(self, object_id) -> Mapping: ...

    # Physical-page operations are delegated as well. A slot manager must not
    # inspect PagePool-specific fields such as page.geometry or page.physical.
    def validate_slot(self, object_id) -> None: ...

    def validate_access(self, object_id, *, owner=None) -> None: ...

    def validate_read(self, object_id) -> None: ...

    def acquire_transfer(self, object_id, owner) -> None: ...

    def release_transfer(self, object_id, owner) -> None: ...

    def pin_slot(self, object_id, owner) -> None: ...

    def unpin_slot(self, object_id, owner) -> None: ...

    def page_views(self, layer, object_id) -> tuple: ...

    def page_table(self, layer, object_ids) -> Any: ...

    def validate_version(self, object_id, version) -> None: ...

    def step(self, access, *, request_id=None) -> MemoryStep: ...
