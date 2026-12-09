"""Explicit semantic compatibility; missing evidence never implies reuse."""

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Compatibility(StrEnum):
    REUSABLE = "reusable"
    TRANSFORMABLE = "transformable"
    INVALID = "invalid"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CompatibilityDescriptor:
    model_id: str
    schema: str
    semantics: str
    dependencies: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if any(
            not isinstance(x, str) or not x
            for x in (self.model_id, self.schema, self.semantics)
        ):
            raise ValueError(
                "Compatibility descriptors require named schema and semantics"
            )
        values = tuple(sorted(tuple(x) for x in self.dependencies))
        if any(
            len(x) != 2 or any(not isinstance(v, str) or not v for v in x)
            for x in values
        ):
            raise ValueError(
                "Dependencies require nonempty component and fingerprint pairs"
            )
        if len({x[0] for x in values}) != len(values):
            raise ValueError("Duplicate dependency component")
        object.__setattr__(self, "dependencies", values)


@dataclass(frozen=True)
class SchemaTransform:
    """A declarative, algorithm-agnostic schema conversion.

    ``axis_order`` is the destination order of the source dimensions and
    ``pad`` appends zeros to each dimension. Verification tolerances are
    explicit, so "numerically equivalent" is never an implicit judgement.
    """

    source_schema: str
    target_schema: str
    axis_order: tuple[int, ...] = ()
    pad: tuple[tuple[int, int], ...] = ()
    atol: float = 0.0
    rtol: float = 0.0

    def __post_init__(self):
        if not isinstance(self.source_schema, str) or not self.source_schema:
            raise ValueError("Transforms require a named source schema")
        if not isinstance(self.target_schema, str) or not self.target_schema:
            raise ValueError("Transforms require a named target schema")
        if self.source_schema == self.target_schema:
            raise ValueError("A transform must change the schema")
        order = tuple(self.axis_order)
        if order and sorted(order) != list(range(len(order))):
            raise ValueError("Transform axis order must be a permutation")
        pads = tuple(tuple(x) for x in self.pad)
        if any(
            len(x) != 2 or any(type(v) is not int or v < 0 for v in x)
            for x in pads
        ):
            raise ValueError("Transform padding requires nonnegative integer pairs")
        if self.atol < 0 or self.rtol < 0:
            raise ValueError("Transform tolerances must be nonnegative")
        object.__setattr__(self, "axis_order", order)
        object.__setattr__(self, "pad", pads)


@dataclass(frozen=True)
class CompatibilityDecision:
    status: Compatibility
    reason: str
    fingerprint: str = ""
    transform: SchemaTransform | None = None


class CompatibilityPolicy(Protocol):
    def check(
        self, source: CompatibilityDescriptor, target: CompatibilityDescriptor
    ) -> CompatibilityDecision: ...


class ExactCompatibility:
    def check(self, source, target):
        if source.schema != target.schema or source.semantics != target.semantics:
            return CompatibilityDecision(
                Compatibility.INVALID, "Schema or execution semantics changed"
            )
        if source.dependencies and source == target:
            return CompatibilityDecision(
                Compatibility.REUSABLE, "Exact dependency identity"
            )
        return CompatibilityDecision(
            Compatibility.UNKNOWN, "No proof of equivalent dependencies"
        )


class DependencyClosureCompatibility:
    """Judge reuse from the dependency closure the *consumer* declares.

    Only components named by ``target.dependencies`` are compared. A component
    the source does not fingerprint is missing evidence (``UNKNOWN``), a
    fingerprint that differs is a real change (``INVALID``), and extra source
    dependencies outside that closure never block reuse. A schema difference is
    ``TRANSFORMABLE`` only when a conversion was registered explicitly.
    """

    def __init__(self, transforms=()):
        self._transforms = {}
        for transform in transforms:
            self.register(transform)

    def register(self, transform):
        if not isinstance(transform, SchemaTransform):
            raise TypeError("Transforms must be SchemaTransform instances")
        key = (transform.source_schema, transform.target_schema)
        if key in self._transforms:
            raise ValueError(f"Duplicate schema transform {key[0]} -> {key[1]}")
        self._transforms[key] = transform
        return transform

    def transform(self, source_schema, target_schema):
        return self._transforms.get((source_schema, target_schema))

    def check(self, source, target):
        fingerprint = f"{_fingerprint(source)}->{_fingerprint(target)}"
        if source.semantics != target.semantics:
            return CompatibilityDecision(
                Compatibility.INVALID,
                "Schema or execution semantics changed",
                fingerprint,
            )
        if source.model_id != target.model_id:
            # State never crosses model identities without explicit evidence.
            return CompatibilityDecision(
                Compatibility.UNKNOWN,
                f"No proof across model identities {source.model_id} -> {target.model_id}",
                fingerprint,
            )
        closure = dict(target.dependencies)
        if not closure:
            return CompatibilityDecision(
                Compatibility.UNKNOWN,
                "Consumer declared no dependency fingerprints",
                fingerprint,
            )
        available = dict(source.dependencies)
        missing = sorted(name for name in closure if name not in available)
        if missing:
            return CompatibilityDecision(
                Compatibility.UNKNOWN,
                "Missing dependency fingerprints: " + ", ".join(missing),
                fingerprint,
            )
        changed = sorted(name for name in closure if available[name] != closure[name])
        if changed:
            return CompatibilityDecision(
                Compatibility.INVALID,
                "Dependency closure changed: " + ", ".join(changed),
                fingerprint,
            )
        if source.schema == target.schema:
            return CompatibilityDecision(
                Compatibility.REUSABLE,
                "Dependency closure and schema identical",
                fingerprint,
            )
        transform = self._transforms.get((source.schema, target.schema))
        if transform is None:
            return CompatibilityDecision(
                Compatibility.INVALID,
                f"No schema conversion from {source.schema} to {target.schema}",
                fingerprint,
            )
        return CompatibilityDecision(
            Compatibility.TRANSFORMABLE,
            f"Schema conversion {source.schema} -> {target.schema}",
            fingerprint,
            transform,
        )


def require_compatible(policy, source, target, *, ledger=None, object_id=None):
    decision = policy.check(source, target)
    if ledger is not None and object_id is not None:
        ledger.record_decision(
            object_id, decision.status, decision.reason, decision.fingerprint
        )
    if decision.status != Compatibility.REUSABLE:
        raise ValueError(f"State compatibility is {decision.status}: {decision.reason}")
    return decision


def _fingerprint(descriptor):
    material = "\n".join(
        (
            descriptor.model_id,
            descriptor.schema,
            descriptor.semantics,
            *(f"{name}={value}" for name, value in descriptor.dependencies),
        )
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
