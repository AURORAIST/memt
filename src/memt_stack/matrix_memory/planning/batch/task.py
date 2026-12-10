"""Declarative task model for experimental VABP batch planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ...adapters.contract import OperatorDescriptor
from ...execution.page_output_plan import PageOutputDecomposition
from ..batch.tile_scratch import TileScratch


@dataclass(frozen=True)
class PageTaskOperation:
    """Order-independent full-output-Page kernel with an optional R2 pipeline.

    ``pipeline_depth=1`` keeps the serial VABP path. ``pipeline_depth=2`` opts
    into R2's bounded asynchronous Page pipeline; Tile callbacks are still
    submitted serially on its compute stream and must not depend on Tile order.
    """

    policy: PageOutputDecomposition
    kernel: object
    ready_window: int = 8
    scratch: TileScratch | None = None
    pipeline_depth: int = 1

    def __post_init__(self):
        if not all(callable(getattr(self.policy, name, None)) for name in
                   ("validate_output", "read_regions", "workspace_bytes")):
            raise TypeError("page operation requires PageOutputDecomposition")
        if self.scratch is not None and not isinstance(self.scratch, TileScratch):
            raise TypeError("scratch must be TileScratch")
        if not callable(self.kernel):
            raise TypeError("page operation requires a callable kernel")
        if type(self.ready_window) is not int or self.ready_window <= 0:
            raise ValueError("ready_window must be a positive integer")
        if type(self.pipeline_depth) is not int or self.pipeline_depth not in (1, 2):
            raise ValueError("pipeline_depth must be 1 (serial) or 2 (R2 two-slot pipeline)")


@dataclass(frozen=True)
class TaskSpec:
    """One declared operation; execution remains owned by GMMR Runtime.

    `operation` may be a concrete GMMR StreamingOperation/reducer, or an
    adapter OperatorDescriptor. Update tasks use destination as input zero and
    bind its current version only after predecessor commits.
    """

    task_id: str
    kind: Literal["map", "reduce", "page", "update"]
    sources: tuple[object, ...]
    operation: object
    destination: object | None = None
    after: tuple[str, ...] = ()
    read_mode: Literal["batch_snapshot", "after_dependencies"] = "batch_snapshot"
    adapter_contract: object | None = None

    @classmethod
    def from_adapter(
        cls,
        task_id: str,
        contract,
        operator_name: str,
        sources,
        *,
        destination=None,
        after=(),
        read_mode="batch_snapshot",
    ) -> "TaskSpec":
        """Create a task from an opened contract; update sources exclude input zero."""
        if not callable(getattr(contract, "describe", None)) or not callable(
            getattr(contract, "operators", None)
        ):
            raise TypeError("contract must implement MemoryContract.describe/operators")
        matches = [
            operator for operator in contract.operators()
            if isinstance(operator, OperatorDescriptor) and operator.name == operator_name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"adapter contract must expose exactly one operator named {operator_name!r}"
            )
        operator = matches[0]
        if operator.kind not in ("map", "reduce", "update"):
            raise ValueError(
                f"VABP does not support adapter operator kind {operator.kind!r}"
            )
        return cls(
            task_id=task_id,
            kind=operator.kind,
            sources=tuple(sources),
            operation=operator,
            destination=destination,
            after=after,
            read_mode=read_mode,
            adapter_contract=contract,
        )

    @property
    def operator_descriptor(self) -> OperatorDescriptor | None:
        return self.operation if isinstance(self.operation, OperatorDescriptor) else None

    def build_operation(self):
        """Build a fresh adapter operator, or return the supplied low-level op."""
        if self.operator_descriptor is not None:
            return self.operator_descriptor.build()
        return self.operation

    def __post_init__(self):
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a non-empty string")
        if self.kind not in ("map", "reduce", "page", "update"):
            raise ValueError("kind must be map, reduce, page or update")
        object.__setattr__(self, "sources", tuple(self.sources))
        if isinstance(self.after, str):
            raise TypeError("after must be a sequence of task IDs, not one string")
        object.__setattr__(self, "after", tuple(self.after))
        if any(not isinstance(task_id, str) or not task_id for task_id in self.after):
            raise ValueError("after entries must be non-empty task ID strings")
        if not self.sources and self.kind != "update":
            raise ValueError("a task must have at least one source (update uses its destination as input zero)")
        if self.kind == "reduce" and (len(self.sources) != 1 or self.destination is not None):
            raise ValueError("reduce requires one source and no destination")

        if self.kind == "update" and self.destination is None:
            raise ValueError("update task requires a destination; sources are additional operands")
        if self.kind == "update" and self.read_mode != "after_dependencies":
            raise ValueError("update tasks require read_mode='after_dependencies' for version-correct dynamic binding")

        if self.kind == "page" and (self.destination is None
                or not isinstance(self.operation, PageTaskOperation)):
            raise ValueError("page task requires a destination and PageTaskOperation")

        operator = self.operator_descriptor
        if operator is not None:
            if self.adapter_contract is None:
                raise ValueError("an adapter OperatorDescriptor requires its MemoryContract")
            if operator.kind != self.kind:
                raise ValueError("TaskSpec kind must match the adapter OperatorDescriptor")
            expected_inputs = len(self.sources) + (1 if self.kind == "update" else 0)
            if operator.input_count != expected_inputs:
                raise ValueError(
                    f"operator {operator.name!r} expects {operator.input_count} input(s), "
                    f"got {expected_inputs}"
                )
            if not callable(getattr(self.adapter_contract, "describe", None)) or not callable(
                getattr(self.adapter_contract, "operators", None)
            ):
                raise TypeError("adapter_contract must implement MemoryContract")
            if not any(
                isinstance(item, OperatorDescriptor)
                and item.name == operator.name
                and item.kind == operator.kind
                for item in self.adapter_contract.operators()
            ):
                raise ValueError("OperatorDescriptor is not exposed by adapter_contract")
        else:
            if self.adapter_contract is not None:
                raise ValueError("adapter_contract requires an OperatorDescriptor operation")
            if self.kind == "update":
                raise TypeError("update tasks require an adapter update OperatorDescriptor")
            if self.kind == "map" and not callable(getattr(self.operation, "process_tile", None)):
                if not callable(getattr(self.operation, "process_tile_with_dependencies", None)):
                    raise TypeError(
                        "map operation must implement the GMMR StreamingOperation contract"
                    )
            if self.kind == "reduce" and not callable(getattr(self.operation, "consume_tile", None)):
                raise TypeError("reduce operation must implement the GMMR reducer contract")

        if self.read_mode not in ("batch_snapshot", "after_dependencies"):
            raise ValueError("unsupported read_mode")
        if len(set(self.after)) != len(self.after):
            raise ValueError("after contains duplicate task IDs")
        if self.task_id in self.after:
            raise ValueError("a task cannot depend on itself")


@dataclass(frozen=True)
class BatchSpec:
    """An immutable set of tasks targeting one Runtime."""

    tasks: tuple[TaskSpec, ...]

    def __post_init__(self):
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if any(not isinstance(task, TaskSpec) for task in self.tasks):
            raise TypeError("tasks must contain only TaskSpec instances")
        if not self.tasks:
            raise ValueError("batch must contain at least one task")
        ids = [task.task_id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("task_id values must be unique within a batch")
        known = set(ids)
        for task in self.tasks:
            unknown = set(task.after) - known
            if unknown:
                raise ValueError(f"task {task.task_id!r} has unknown dependencies: {sorted(unknown)}")

    def by_id(self):
        return {task.task_id: task for task in self.tasks}
