"""Invalidate memory roots by scope without exposing half-invalid state.

The coordinator owns the object dependency graph (who was derived from whom)
and performs only two kinds of mutation: dropping an Active Root and recording
the invalidation. Every fallible check runs *before* the Active Roots change, so
an injected failure leaves the previous, complete roots readable.
"""

from dataclasses import dataclass
from enum import StrEnum
from time import monotonic_ns
from uuid import uuid4

import torch

from memt_stack.inference.runtime.matrix.conversion import convert


class InvalidationScope(StrEnum):
    LOCAL = "local"
    UPSTREAM = "upstream"
    GLOBAL = "global"


class RebuildUnavailable(RuntimeError):
    def __init__(self, object_id):
        super().__init__(f"No rebuild source for object {object_id!r}")
        self.object_id = object_id


@dataclass(frozen=True)
class InvalidationResult:
    scope: InvalidationScope
    object_ids: tuple[str, ...]
    reason: str


class InvalidationCoordinator:
    def __init__(self, segments, *, ledger=None, resource_ledger=None):
        self.segments = segments
        self.ledger = (
            ledger if ledger is not None else getattr(segments, "_ledger", None)
        )
        self.resource_ledger = resource_ledger
        self.resource_ledger_errors = 0
        self._parents = {}
        self._sources = {}
        # Last published generation survives root removal so a rebuilt root
        # cannot accidentally restart at generation zero.
        self._invalidated_generations = {}

    def _record_resource_event(self, event_type, **fields):
        if self.resource_ledger is None:
            return
        try:
            self.resource_ledger.record(event_type, **fields)
        except Exception:
            self.resource_ledger_errors += 1

    def register(self, object_id, *, parents=(), rebuild_source=None):
        self._parents[object_id] = set(parents)
        if rebuild_source is not None:
            self._sources[object_id] = rebuild_source
        return object_id

    def forget(self, object_id):
        self._parents.pop(object_id, None)
        self._sources.pop(object_id, None)
        self._invalidated_generations.pop(object_id, None)

    def upstream(self, object_id):
        """Transitive dependents of ``object_id`` plus the object itself."""
        affected, frontier = {object_id}, [object_id]
        while frontier:
            current = frontier.pop()
            for candidate, parents in self._parents.items():
                if current in parents and candidate not in affected:
                    affected.add(candidate)
                    frontier.append(candidate)
        return tuple(sorted(affected))

    def plan(self, object_id, scope):
        """Return the active objects a scope would invalidate, deterministically."""
        scope = InvalidationScope(scope)
        if scope is InvalidationScope.LOCAL:
            candidates = (object_id,)
        elif scope is InvalidationScope.UPSTREAM:
            candidates = self.upstream(object_id)
        else:
            candidates = tuple(sorted(self.segments.active))
        return tuple(name for name in candidates if name in self.segments.active)

    def invalidate(
        self, object_id, scope, reason, *, hook=None, require_rebuild=False,
        patch_id=None, model_version=None,
    ):
        scope = InvalidationScope(scope)
        started_ns = monotonic_ns()
        affected = ()
        generations = {}
        published = False
        try:
            # One critical section: planning, checks, injection and mutation all
            # see the same active set; nothing mutates before the hook can fail.
            with self.segments._lock:
                affected = self.plan(object_id, scope)
                busy = self._writers(affected)
                if busy:
                    raise RuntimeError(
                        "Cannot invalidate objects with active writers: "
                        + ", ".join(busy)
                    )
                if require_rebuild:
                    for name in affected:
                        self.require_rebuild_source(name)
                generations = {
                    name: self.segments.active[name].generation for name in affected
                }
                if hook is not None:
                    hook(affected)
                self.segments.drop_many(affected)
                published = True
                for name in affected:
                    self._invalidated_generations[name] = generations[name]
                    if self.ledger is not None:
                        self.ledger.record_invalidation(
                            name, f"{scope.value}: {reason}"
                        )
        except BaseException as exc:
            if affected and all(name not in self.segments.active for name in affected):
                published = True
            self._record_resource_event(
                "invalidate",
                object_id=object_id,
                model_version=model_version,
                patch_id=patch_id,
                start_ns=started_ns,
                end_ns=monotonic_ns(),
                status="completed" if published else "failed",
                reason=reason if published else type(exc).__name__,
                metadata={
                    "scope": scope.value,
                    "requested_object_id": object_id,
                    "affected_object_ids": list(affected),
                    "error": str(exc),
                    "post_publish_error": bool(published),
                },
            )
            raise

        ended_ns = monotonic_ns()
        if not affected:
            self._record_resource_event(
                "invalidate",
                object_id=object_id,
                model_version=model_version,
                patch_id=patch_id,
                start_ns=started_ns,
                end_ns=ended_ns,
                status="noop",
                reason=reason,
                metadata={"scope": scope.value, "affected_count": 0},
            )
        else:
            for name in affected:
                self._record_resource_event(
                    "invalidate",
                    object_id=name,
                    logical_version=str(generations[name]),
                    model_version=model_version,
                    patch_id=patch_id,
                    start_ns=started_ns,
                    end_ns=ended_ns,
                    status="completed",
                    reason=reason,
                    metadata={
                        "scope": scope.value,
                        "requested_object_id": object_id,
                        "affected_count": len(affected),
                    },
                )
        return InvalidationResult(scope, affected, reason)

    def rebuild(
        self, object_id, contract, *, source=None, hook=None,
        patch_id=None, model_version=None,
    ):
        """Build outside the active root, then atomically publish validated data.

        The registered source is a callable returning a complete matrix mapping.
        It must produce the target semantics; no dependency reuse is inferred.
        """
        started_ns = monotonic_ns()
        try:
            origin = self.require_rebuild_source(object_id, source=source)
            if object_id in self.segments.active:
                with self.segments.snapshot(object_id) as base:
                    values = origin(contract)
                    root = self._publish_prepared(
                        object_id, base, contract, values, hook
                    )
            else:
                if object_id not in self._invalidated_generations:
                    raise KeyError(
                        f"Object {object_id!r} has neither an active nor invalidated root"
                    )
                values = origin(contract)
                prepared = f"__rebuild__{uuid4().hex}"
                self.segments.create(prepared, contract, values)
                try:
                    if hook is not None:
                        hook()
                    root = self.segments.publish_rebuilt(
                        object_id,
                        prepared,
                        generation=self._invalidated_generations[object_id] + 1,
                    )
                finally:
                    if prepared in self.segments.active:
                        self.segments.drop(prepared)
                self._invalidated_generations.pop(object_id, None)
        except BaseException as exc:
            self._record_resource_event(
                "rebuild",
                object_id=object_id,
                model_version=model_version,
                patch_id=patch_id,
                start_ns=started_ns,
                end_ns=monotonic_ns(),
                status="failed",
                reason=type(exc).__name__,
                metadata={"error": str(exc)},
            )
            raise
        self._record_resource_event(
            "rebuild",
            object_id=object_id,
            logical_version=str(root.generation),
            model_version=model_version,
            patch_id=patch_id,
            start_ns=started_ns,
            end_ns=monotonic_ns(),
            status="completed",
            metadata={"operation": "registered_source_rebuild"},
        )
        return root

    def convert_and_publish(
        self, object_id, contract, *, expected, hook=None,
        patch_id=None, model_version=None,
    ):
        """Conversion requires an independent numerical oracle for every matrix."""
        started_ns = monotonic_ns()
        try:
            with self.segments.snapshot(object_id) as base:
                if set(expected) != set(contract.descriptors):
                    raise ValueError(
                        "Conversion requires a complete expected matrix mapping"
                    )
                values = {}
                for descriptor in contract.matrices:
                    original = base.descriptors[descriptor.matrix_id]
                    value = torch.empty(
                        original.shape,
                        dtype=torch.float32,
                        device=self.segments.pages.device,
                    )
                    self.segments.read_into(base, original.region, value)
                    produced = convert(
                        self.segments.policy,
                        base.compatibility,
                        contract.compatibility,
                        value,
                        expected=expected[descriptor.matrix_id],
                    )
                    if base.compatibility == contract.compatibility:
                        torch.testing.assert_close(
                            produced, expected[descriptor.matrix_id], rtol=0, atol=0
                        )
                    values[descriptor.matrix_id] = produced
                root = self._publish_prepared(
                    object_id, base, contract, values, hook
                )
        except BaseException as exc:
            self._record_resource_event(
                "transform",
                object_id=object_id,
                model_version=model_version,
                patch_id=patch_id,
                start_ns=started_ns,
                end_ns=monotonic_ns(),
                status="failed",
                reason=type(exc).__name__,
                metadata={"error": str(exc)},
            )
            raise
        self._record_resource_event(
            "transform",
            object_id=object_id,
            logical_version=str(root.generation),
            model_version=model_version,
            patch_id=patch_id,
            start_ns=started_ns,
            end_ns=monotonic_ns(),
            status="completed",
            metadata={"operation": "verified_schema_conversion"},
        )
        return root

    def _publish_prepared(self, object_id, base, contract, values, hook):
        if set(values) != set(contract.descriptors):
            raise ValueError("Rebuild must produce all target matrices")
        if any(not torch.isfinite(value).all() for value in values.values()):
            raise ValueError("Rebuild produced non-finite state")
        prepared = f"__rebuild__{uuid4().hex}"
        self.segments.create(prepared, contract, values)
        try:
            if hook is not None:
                hook()
            root = self.segments.replace_root(object_id, base, prepared)
        finally:
            if prepared in self.segments.active:
                self.segments.drop(prepared)
        if self.ledger is not None:
            self.ledger.record_invalidation(
                object_id, "Atomic rebuild/conversion published"
            )
        return root

    def require_rebuild_source(self, object_id, *, source=None):
        origin = source if source is not None else self._sources.get(object_id)
        if origin is None:
            if self.ledger is not None:
                self.ledger.record_invalidation(
                    object_id, "No rebuild source available"
                )
            raise RebuildUnavailable(object_id)
        return origin

    def _writers(self, object_ids):
        writers = getattr(self.segments, "writers", ())
        return [name for name in object_ids if name in writers]
