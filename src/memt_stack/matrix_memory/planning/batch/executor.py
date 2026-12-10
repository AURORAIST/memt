"""Serial VABP batch executor using GMMR's existing streaming runtime."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType

from ..._internal import check_metadata_room, check_storage_room, host_window
from ...core.managed import execute_map, execute_reduce, validate_native_budget
from ...core.transaction import CommitResult
from ...execution.compute_scope import ScratchLifetimePlan
from ...execution.page_output_pipeline import admit_page_output_pipeline
from ...execution.page_output_plan import BoundSource, PageOutputPlan
from ...execution.streaming import StreamingExecutor
from ..batch.footprint import BatchBindings, VersionAwareCostModel
from ..batch.task import BatchSpec
from ..batch.tile_scratch import TileScratchAdmission, preflight_tile_scratch
from ..batch.vabp import PlanReport, VABPPlanner
from ..live.live_pages import LivePageReport, execute_live_page_pipeline, execute_live_page_plan
from ..live.live_tasks import LiveTaskReport, LiveTaskScheduler, score_prefix
from ..live.resource_availability import observe_resources


@dataclass(frozen=True)
class TaskAdmission:
    """Preflighted GMMR execution plan for one batch task."""

    operation: object
    source_descriptors: tuple
    output_descriptor: object | None
    access_plan: object | None
    scratch_admission: TileScratchAdmission | None = None


@dataclass(frozen=True)
class PageTaskResult:
    """Receipt for one committed live Page task; no borrowed views escape."""

    commit: CommitResult
    live: LivePageReport
    source_manifest_ids: tuple[str, ...]


@dataclass(frozen=True)
class BatchExecutionResult:
    """Results from a fully completed serial batch."""

    plan: PlanReport
    results: object
    completed_task_ids: tuple[str, ...]
    committed_task_ids: tuple[str, ...]
    admissions: object
    live_tasks: LiveTaskReport | None = None


class BatchExecutionError(RuntimeError):
    """A task failed after zero or more earlier tasks had completed."""

    def __init__(
        self,
        task_id: str | None,
        completed_task_ids,
        committed_task_ids,
        completed_results,
        cause: Exception,
    ):
        self.task_id = task_id
        self.completed_task_ids = tuple(completed_task_ids)
        self.committed_task_ids = tuple(committed_task_ids)
        self.completed_results = MappingProxyType(dict(completed_results))
        self.cause = cause
        location = "before dispatch" if task_id is None else f"at task {task_id!r}"
        super().__init__(
            f"VABP batch stopped {location}; "
            f"{len(self.completed_task_ids)} task(s) completed and "
            f"{len(self.committed_task_ids)} task(s) committed: {cause}"
        )


class _ProfiledOperation:
    """Apply adapter resource/dependency declarations to a concrete operator."""

    def __init__(self, operation, workspace_bytes, decomposition):
        self._operation = operation
        self.workspace_bytes = workspace_bytes
        self._decomposition = decomposition

    def dependencies(self, tile):
        dependencies = []
        operator_dependencies = getattr(self._operation, "dependencies", None)
        if callable(operator_dependencies):
            declared = operator_dependencies(tile)
            if declared:
                dependencies.extend(declared)
        adapter_dependencies = self._decomposition.dependencies(tile)
        if adapter_dependencies:
            dependencies.extend(adapter_dependencies)
        return tuple(dependencies)

    def dependency_mode(self):
        mode = getattr(self._operation, "dependency_mode", None)
        return mode() if callable(mode) else (mode or "snapshot-input")

    def __getattr__(self, name):
        return getattr(self._operation, name)


class VABPExecutor:
    """Execute a dependency-constrained batch through GMMR's existing runtime.

    This is an experimental planner entry point, not a second storage or
    execution engine. Map/reduce tasks use GMMR's managed streaming path;
    Page tasks may opt into the existing bounded two-slot Page pipeline. A
    task's commit is its visibility barrier for successors.

    Batch execution is fail-fast but not batch-atomic: successful earlier
    transactions remain committed if a later task fails.
    """

    def __init__(self, runtime, *, planner=None, live_task_window=8):
        if live_task_window is not None and (type(live_task_window) is not int or live_task_window <= 0):
            raise ValueError("live_task_window must be a positive integer or None")
        self.runtime = runtime
        self.planner = planner
        self.live_task_window = live_task_window

    def _validate_in_place_modes(self, batch: BatchSpec):
        prior_writers = set()
        for task in batch.tasks:
            if task.destination is not None:
                destination_id = task.destination.object_id
                source_ids = {handle.object_id for handle in task.sources}
                if destination_id in source_ids and destination_id in prior_writers:
                    if task.read_mode != "after_dependencies":
                        raise ValueError(
                            f"in-place task {task.task_id!r} follows an earlier write "
                            f"to {destination_id!r}; use read_mode='after_dependencies'"
                        )
                prior_writers.add(destination_id)

    def _build_operation(self, task, source_snapshots):
        descriptor = task.operator_descriptor
        if descriptor is not None and descriptor.kind == "update":
            return descriptor
        operation = task.build_operation()
        if descriptor is None:
            return operation

        if not callable(getattr(descriptor.decomposition, "tile_shape", None)) or not callable(
            getattr(descriptor.decomposition, "dependencies", None)
        ):
            raise TypeError("adapter decomposition must implement tile_shape/dependencies")

        adapter_memory = task.adapter_contract.describe(task.sources[0])
        source_descriptors = tuple(
            handle.descriptor(snapshot)
            for handle, snapshot in zip(task.sources, source_snapshots)
        )
        source_descriptor = source_descriptors[0]
        if any(
            item.shape != source_descriptor.shape
            or item.page_shape != source_descriptor.page_shape
            for item in source_descriptors[1:]
        ):
            raise ValueError("adapter map inputs must share shape and logical Page shape")

        tile_shape = tuple(
            descriptor.decomposition.tile_shape(adapter_memory, self.runtime.budget)
        )
        if len(tile_shape) != source_descriptor.rank or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0
            for dim in tile_shape
        ):
            raise ValueError("adapter decomposition returned an invalid Tile shape")
        if tile_shape != source_descriptor.page_shape:
            raise ValueError(
                f"adapter operator {descriptor.name!r} selected Tile shape {tile_shape}, "
                f"but this VABP executor currently requires complete logical Pages "
                f"{source_descriptor.page_shape}"
            )

        tile_elements = prod(
            min(dim, tile) for dim, tile in zip(source_descriptor.shape, tile_shape)
        )
        tile_bytes = sum(
            tile_elements * item.itemsize for item in source_descriptors
        )
        if task.destination is not None:
            matching_snapshot = next(
                (
                    snapshot
                    for handle, snapshot in zip(task.sources, source_snapshots)
                    if handle.object_id == task.destination.object_id
                ),
                None,
            )
            destination_descriptor = (
                task.destination.descriptor(matching_snapshot)
                if matching_snapshot is not None
                else task.destination.descriptor()
            )
            tile_bytes += tile_elements * destination_descriptor.itemsize
        if tile_bytes > descriptor.resource.max_tile_bytes:
            raise ValueError(
                f"adapter operator {descriptor.name!r} Page Tile requires {tile_bytes} "
                f"bytes, exceeding its declared max_tile_bytes "
                f"{descriptor.resource.max_tile_bytes}"
            )

        workspace_bytes = descriptor.resource.workspace_for(tile_shape)
        return _ProfiledOperation(
            operation, workspace_bytes, descriptor.decomposition
        )

    def _source_snapshots(self, task, bindings, stack):
        if task.read_mode == "batch_snapshot":
            return tuple(
                bindings.snapshot_for(task.task_id, handle)
                for handle in task.sources
            )

        snapshots_by_object = {}
        with self.runtime._metadata_lock:
            for handle in task.sources:
                handle._ensure_open()
                if handle.object_id not in snapshots_by_object:
                    snapshots_by_object[handle.object_id] = stack.enter_context(
                        handle.snapshot()
                    )
        return tuple(
            snapshots_by_object[handle.object_id] for handle in task.sources
        )

    def _destination_snapshot(self, task, source_snapshots, stack):
        destination = task.destination
        if destination is None:
            return None
        matches = [
            snapshot
            for handle, snapshot in zip(task.sources, source_snapshots)
            if handle.object_id == destination.object_id
        ]
        if matches:
            first = matches[0]
            if any(item.manifest_id != first.manifest_id for item in matches[1:]):
                raise ValueError("aliased sources do not share one destination Snapshot")
            return first
        with self.runtime._metadata_lock:
            destination._ensure_open()
            return stack.enter_context(destination.snapshot())

    def _preflight(self, batch: BatchSpec, bindings: BatchBindings):
        """Preflight static tasks; defer dynamic update binding until dispatch."""
        admissions = {}
        storage_required = 0
        metadata_required = 0

        with StreamingExecutor(self.runtime) as executor:
            for task in batch.tasks:
                with ExitStack() as stack:
                    source_snapshots = self._source_snapshots(task, bindings, stack)
                    operation = self._build_operation(task, source_snapshots)
                    source_descriptors = tuple(
                        handle.descriptor(snapshot)
                        for handle, snapshot in zip(task.sources, source_snapshots)
                    )

                    if task.kind == "update":
                        if task.destination is None or task.operator_descriptor is None:
                            raise ValueError("update task requires an adapter update descriptor and destination")
                        if task.read_mode != "after_dependencies":
                            raise ValueError("dynamic update requires after_dependencies binding")
                        admissions[task.task_id] = TaskAdmission(
                            operation=task.operator_descriptor,
                            source_descriptors=(),
                            output_descriptor=None,
                            access_plan=None,
                        )
                        continue

                    scratch_admission = None
                    if task.kind == "page":
                        destination_snapshot = self._destination_snapshot(task, source_snapshots, stack)
                        output_descriptor = task.destination.descriptor(destination_snapshot)
                        # Admission checks geometry and current resource requirements.
                        # No bound plan or future PageVersion escapes this scope.
                        page_plan = PageOutputPlan(
                            self.runtime, tuple(BoundSource(h, snap) for h, snap in
                                                zip(task.sources, source_snapshots, strict=True)),
                            output_descriptor, operation.policy,
                        )
                        access_plan = page_plan.preflight()
                        if operation.scratch is not None:
                            scratch_admission = preflight_tile_scratch(page_plan, operation.scratch)
                        if operation.pipeline_depth == 2:
                            # Validate the full two-slot working set before any
                            # earlier task in this batch can publish.
                            admit_page_output_pipeline(page_plan, scratch=operation.scratch)
                        storage_required += output_descriptor.logical_nbytes
                        metadata_required += 2 * output_descriptor.page_count + 4
                    elif task.kind == "map":
                        destination_snapshot = self._destination_snapshot(
                            task, source_snapshots, stack
                        )
                        output_descriptor = (
                            task.destination.descriptor(destination_snapshot)
                            if task.destination is not None
                            else source_descriptors[0]
                        )
                        if any(
                            descriptor.shape != output_descriptor.shape
                            for descriptor in source_descriptors
                        ):
                            raise ValueError(
                                f"task {task.task_id!r} has incompatible source/output shapes"
                            )
                        if any(
                            descriptor.page_shape != output_descriptor.page_shape
                            for descriptor in source_descriptors
                        ):
                            raise ValueError(
                                f"task {task.task_id!r} requires aligned complete Page Tiles"
                            )

                        access_plan = executor._build_map_plan(
                            source_descriptors,
                            output_descriptor,
                            operation,
                            pipeline_depth=1,
                        )
                        validate_native_budget(executor, access_plan)
                        dependencies, mode = executor._dependency_contract(operation)
                        if dependencies is not None:
                            executor._validate_dependencies(
                                access_plan, operation, source_descriptors,
                                mode, dependencies,
                            )
                        storage_required += output_descriptor.logical_nbytes
                        metadata_required += 2 * output_descriptor.page_count + 4
                    else:
                        output_descriptor = None
                        descriptor = source_descriptors[0]
                        access_plan = executor._build_reduce_plan(descriptor, operation)
                        validate_native_budget(executor, access_plan)
                        page_bytes = prod(
                            min(dim, page)
                            for dim, page in zip(descriptor.shape, descriptor.page_shape)
                        ) * descriptor.itemsize
                        if (
                            self.runtime.budget is not None
                            and 3 * page_bytes > host_window(self.runtime)
                        ):
                            raise ValueError(
                                f"task {task.task_id!r} reduction Page exceeds the Host window"
                            )

                    admissions[task.task_id] = TaskAdmission(
                        operation=operation,
                        source_descriptors=source_descriptors,
                        output_descriptor=output_descriptor,
                        access_plan=access_plan,
                        scratch_admission=scratch_admission,
                    )

        # Check the aggregate upper bound up front. This is not a reservation;
        # per-task checks remain in GMMR's execution path in case external
        # transactions consume capacity before a later task executes.
        check_storage_room(self.runtime, storage_required)
        check_metadata_room(self.runtime, metadata_required)
        return admissions

    def _live_task_score(self, task, admission, bindings, observation):
        with ExitStack() as stack:
            snapshots = self._source_snapshots(task, bindings, stack)
            descriptors = tuple(h.descriptor(s) for h, s in zip(task.sources, snapshots))
            if descriptors != admission.source_descriptors:
                raise ValueError(f"task {task.task_id!r} descriptors changed after batch preflight")
            destination = self._destination_snapshot(task, snapshots, stack)
            if task.destination.descriptor(destination) != admission.output_descriptor:
                raise ValueError(f"task {task.task_id!r} output descriptor changed after preflight")
            operation = admission.operation
            plan = PageOutputPlan(self.runtime, tuple(BoundSource(h, s) for h, s in
                                                     zip(task.sources, snapshots, strict=True)),
                                  admission.output_descriptor, operation.policy)
            scratch_layout = None if operation.scratch is None else ScratchLifetimePlan.build(
                operation.scratch.specs, operation.scratch.lifetimes,
                alignment=self.runtime.device_pool.alignment)
            return (score_prefix(plan, observation, tile_window=operation.ready_window,
                                 scratch_layout=scratch_layout),
                    tuple(s.manifest_id for s in snapshots))

    @staticmethod
    def _validate_plan(batch, plan):
        """Reject an invalid schedule before any task can publish a version."""
        if not isinstance(plan, PlanReport) or not isinstance(plan.order, tuple):
            raise ValueError("Invalid planner order: expected PlanReport with tuple order")
        tasks, dependencies = VABPPlanner._dependencies(batch)
        order = plan.order
        if (len(order) != len(tasks) or any(not isinstance(task_id, str) for task_id in order)
                or set(order) != set(tasks)):
            raise ValueError("Invalid planner order: each task must appear exactly once")
        completed = set()
        for task_id in order:
            missing = dependencies[task_id] - completed
            if missing:
                raise ValueError(
                    f"Invalid planner order: task {task_id!r} precedes {sorted(missing)}"
                )
            completed.add(task_id)

    def execute(self, batch: BatchSpec) -> BatchExecutionResult:
        if not isinstance(batch, BatchSpec):
            raise TypeError("batch must be a BatchSpec")
        completed = []
        committed = []
        results = {}
        live_report = None

        # A Runtime still admits one compute task at a time. Holding its
        # reentrant execution lock across the batch prevents another managed
        # map/reduce from interleaving between a task's commit and its successor.
        with self.runtime._execution_lock:
            with BatchBindings(self.runtime, batch) as bindings:
                self._validate_in_place_modes(batch)
                admissions = self._preflight(batch, bindings)
                # The offline AccessPlan cost model cannot describe semantic
                # PageOutputPlan reads or future PageVersions. For mixed/page
                # batches use dependency-only task order and live tile costs.
                has_page = any(task.kind in ("page", "update") for task in batch.tasks)
                planner = self.planner or (VABPPlanner() if has_page else VABPPlanner(
                    cost=VersionAwareCostModel(bindings, admissions=admissions)
                ))
                plan = planner.plan(batch)
                if has_page and self.planner is None:
                    plan = replace(plan, policy="dependency-only-page-batch")
                self._validate_plan(batch, plan)
                tasks = batch.by_id()

                live_scheduler = None
                order = plan.order
                if (self.planner is None and self.live_task_window is not None
                        and all(task.kind == "page" for task in batch.tasks)):
                    # Static plan validated the complete dependency graph (including
                    # cycles) before publication. Its order is not used for dispatch.
                    _, dependencies = VABPPlanner._dependencies(batch)

                    def observe():
                        manager = self.runtime.device_residency
                        manager.reap()
                        return observe_resources(manager)

                    def score(task_id, observation):
                        try:
                            return self._live_task_score(tasks[task_id], admissions[task_id], bindings,
                                                         observation)
                        except Exception as exc:
                            raise BatchExecutionError(task_id, completed, committed, results, exc) from exc

                    live_scheduler = LiveTaskScheduler(dependencies, score,
                                                       window=self.live_task_window, observe=observe)

                    def live_order():
                        while len(completed) < len(tasks):
                            try:
                                task_id = live_scheduler.select(completed)
                            except BatchExecutionError:
                                raise
                            except Exception as exc:
                                raise BatchExecutionError(None, completed, committed, results, exc) from exc
                            yield task_id

                    order = live_order()

                for task_id in order:
                    task = tasks[task_id]
                    try:
                        with ExitStack() as stack:
                            source_snapshots = (
                                () if task.kind == "update"
                                else self._source_snapshots(task, bindings, stack)
                            )
                            admission = admissions[task_id]
                            actual_source_descriptors = tuple(
                                handle.descriptor(snapshot)
                                for handle, snapshot in zip(task.sources, source_snapshots)
                            )
                            if task.kind != "update" and actual_source_descriptors != admission.source_descriptors:
                                raise ValueError(
                                    f"task {task_id!r} descriptors changed after batch preflight"
                                )
                            operation = admission.operation
                            if task.kind == "update":
                                # Runtime captures the destination base and all
                                # additional source Snapshots atomically at dispatch.
                                # The task is explicitly after_dependencies, so it
                                # must not reuse batch-admission Snapshots.
                                result = self.runtime.execute_update(
                                    task.destination, task.operator_descriptor,
                                    sources=task.sources,
                                )
                            elif task.kind == "page":
                                destination_snapshot = self._destination_snapshot(task, source_snapshots, stack)
                                if task.destination.descriptor(destination_snapshot) != admission.output_descriptor:
                                    raise ValueError(f"task {task_id!r} output descriptor changed after preflight")
                                # Capture the actual, now-published input versions.
                                # The transaction base check and commit CAS protect
                                # the destination against external direct writes.
                                check_storage_room(self.runtime, admission.output_descriptor.logical_nbytes)
                                check_metadata_room(self.runtime, 2 * admission.output_descriptor.page_count + 4)
                                with task.destination.begin_transaction() as tx:
                                    if tx.base_snapshot.manifest_id != destination_snapshot.manifest_id:
                                        raise ValueError("destination changed before Page task transaction")
                                    live_plan = PageOutputPlan(
                                        self.runtime, tuple(BoundSource(h, snap) for h, snap in
                                                            zip(task.sources, source_snapshots, strict=True)),
                                        admission.output_descriptor, operation.policy,
                                    )
                                    if operation.pipeline_depth == 2:
                                        live = execute_live_page_pipeline(
                                            tx, live_plan, operation.kernel,
                                            ready_window=operation.ready_window,
                                            scratch=operation.scratch,
                                            scratch_admission=admission.scratch_admission,
                                        )
                                    else:
                                        live = execute_live_page_plan(
                                            tx, live_plan, operation.kernel,
                                            ready_window=operation.ready_window,
                                            scratch=operation.scratch,
                                        )
                                    commit = tx.commit()
                                    result = PageTaskResult(commit, live, tuple(
                                        snap.manifest_id for snap in source_snapshots))
                            elif task.kind == "map":
                                destination_snapshot = self._destination_snapshot(
                                    task, source_snapshots, stack
                                )
                                actual_output_descriptor = (
                                    task.destination.descriptor(destination_snapshot)
                                    if task.destination is not None
                                    else actual_source_descriptors[0]
                                )
                                if actual_output_descriptor != admission.output_descriptor:
                                    raise ValueError(
                                        f"task {task_id!r} output descriptor changed after preflight"
                                    )
                                result = execute_map(
                                    self.runtime,
                                    operation,
                                    task.sources,
                                    task.destination,
                                    admission.output_descriptor,
                                    "sequential",
                                    None,
                                    bound_snapshots=source_snapshots,
                                    destination_snapshot=destination_snapshot,
                                )
                            else:
                                result = execute_reduce(
                                    self.runtime,
                                    task.sources[0],
                                    operation,
                                    bound_snapshot=source_snapshots[0],
                                )
                        results[task_id] = result
                        completed.append(task_id)
                        report = result.commit if task.kind in ("page", "update") else getattr(result, "report", None)
                        if report is not None and bool(getattr(report, "committed", False)):
                            committed.append(task_id)
                        bindings.release_task(task_id)
                    except Exception as exc:
                        raise BatchExecutionError(
                            task_id,
                            completed,
                            committed,
                            results,
                            exc,
                        ) from exc

                if live_scheduler is not None:
                    live_report = live_scheduler.report()
                    plan = replace(plan, order=tuple(completed),
                                   estimated_transfer_bytes=0,
                                   scheduler_seconds=plan.scheduler_seconds + live_report.selection_seconds,
                                   candidate_count=live_report.candidate_count,
                                   policy="hierarchical-live-page-batch",
                                   fallback_reason="No total traffic estimate; see live_tasks prefix scores")

        return BatchExecutionResult(
            plan=plan,
            results=MappingProxyType(dict(results)),
            completed_task_ids=tuple(completed),
            committed_task_ids=tuple(committed),
            admissions=MappingProxyType(dict(admissions)),
            live_tasks=live_report,
        )


def execute_batch(runtime, batch: BatchSpec, *, planner=None, live_task_window=8) -> BatchExecutionResult:
    """Convenience wrapper for one experimental VABP batch."""
    return VABPExecutor(runtime, planner=planner, live_task_window=live_task_window).execute(batch)
