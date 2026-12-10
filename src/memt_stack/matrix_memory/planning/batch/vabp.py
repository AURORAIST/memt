"""Deterministic dependency-constrained ready-set planner (experimental)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from ..batch.task import BatchSpec


def choose_ready(ready, *, cost, tie_break):
    """Deterministic greedy selection shared by offline and live planners."""
    scored = []
    for item in ready:
        value = cost(item)
        if type(value) is not int or value < 0:
            raise ValueError("planner cost callback must return a non-negative integer")
        scored.append((value, tie_break(item), item))
    if not scored:
        raise ValueError("No ready candidates")
    value, _, chosen = min(scored, key=lambda entry: entry[:2])
    return chosen, value


@dataclass(frozen=True)
class PlanReport:
    order: tuple[str, ...]
    estimated_transfer_bytes: int
    scheduler_seconds: float
    candidate_count: int
    policy: str
    fallback_reason: str | None = None


class VABPPlanner:
    """Choose a legal serial task order using a caller-supplied incremental cost.

    The cost callback is advisory. If it exposes a `commit(task)` method, the
    planner calls it only after selecting that task, allowing a stateful but
    deterministic cost model to account for reuse across the chosen order.
    """

    def __init__(self, *, cost=None):
        self._cost = cost or (lambda task, completed: 0)

    @staticmethod
    def _dependencies(batch: BatchSpec):
        tasks = batch.by_id()
        deps = {task_id: set(task.after) for task_id, task in tasks.items()}

        # Read-only tasks on an object remain reorderable. If any task writes
        # that object, serialize all of its accesses in batch declaration order.
        # This is intentionally conservative until task-level version binding
        # and write visibility barriers are integrated with Runtime execution.
        accesses = {}
        written_objects = set()
        for task in batch.tasks:
            read_objects = {
                getattr(handle, "object_id", id(handle))
                for handle in task.sources
            }
            for object_id in read_objects:
                accesses.setdefault(object_id, []).append(task.task_id)
            if task.destination is not None:
                object_id = getattr(task.destination, "object_id", id(task.destination))
                accesses.setdefault(object_id, []).append(task.task_id)
                written_objects.add(object_id)

        for object_id in written_objects:
            sequence = accesses[object_id]
            # A task may read and write the same object; it is one access node.
            sequence = list(dict.fromkeys(sequence))
            for previous, current in zip(sequence, sequence[1:]):
                deps[current].add(previous)
        return tasks, deps

    def plan(self, batch: BatchSpec) -> PlanReport:
        if not isinstance(batch, BatchSpec):
            raise TypeError("batch must be a BatchSpec")
        started = perf_counter()
        tasks, deps = self._dependencies(batch)
        completed = set()
        order = []
        estimated = 0
        candidates = 0

        while len(completed) < len(tasks):
            ready = [
                task_id for task_id in tasks
                if task_id not in completed and deps[task_id] <= completed
            ]
            if not ready:
                blocked = sorted(set(tasks) - completed)
                raise ValueError(f"dependency cycle detected among tasks: {blocked}")
            candidates += len(ready)
            chosen, cost = choose_ready(
                ready,
                cost=lambda task_id: self._cost(tasks[task_id], frozenset(completed)),
                tie_break=lambda task_id: task_id,
            )
            estimated += cost
            order.append(chosen)
            completed.add(chosen)
            commit = getattr(self._cost, "commit", None)
            if callable(commit):
                commit(tasks[chosen])

        return PlanReport(
            order=tuple(order),
            estimated_transfer_bytes=estimated,
            scheduler_seconds=perf_counter() - started,
            candidate_count=candidates,
            policy="dependency-constrained-greedy",
        )
