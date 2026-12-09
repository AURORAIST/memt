"""Read/write contracts and execution dependencies independent of storage."""

from dataclasses import dataclass
from enum import StrEnum

from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region


class ExecutionMode(StrEnum):
    FULL_WORKING_SET = "full_working_set"
    TILED = "tiled"


@dataclass(frozen=True)
class ExecutionStage:
    name: str
    depends_on: tuple[str, ...] = ()
    reads: tuple[Region, ...] = ()
    writes: tuple[Region, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        for name in ("reads", "writes"):
            value = tuple(getattr(self, name))
            if any(not isinstance(x, Region) for x in value):
                raise ValueError("Stage access sets require logical regions")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class AccessPlan:
    reads: tuple[Region, ...] = ()
    writes: tuple[Region, ...] = ()
    stages: tuple[ExecutionStage, ...] = ()
    scratch_bytes: int = 0
    mode: ExecutionMode = ExecutionMode.FULL_WORKING_SET
    window_bytes: int = 0

    def __post_init__(self):
        for name in ("reads", "writes", "stages"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if any(not isinstance(x, Region) for x in (*self.reads, *self.writes)):
            raise ValueError("Access sets require logical regions")
        if type(self.scratch_bytes) is not int or self.scratch_bytes < 0:
            raise ValueError("Scratch bytes must be nonnegative")
        if type(self.window_bytes) is not int or self.window_bytes < 0:
            raise ValueError("Window bytes must be nonnegative")
        if self.mode not in tuple(ExecutionMode):
            raise ValueError("Unknown execution capability")
        if self.mode == ExecutionMode.TILED and self.window_bytes <= 0:
            raise ValueError("TILED execution requires a positive window budget")
        seen = set()
        for stage in self.stages:
            if (
                not stage.name
                or stage.name in seen
                or not set(stage.depends_on) <= seen
            ):
                raise ValueError(
                    "Stages must have unique names and topologically ordered dependencies"
                )
            seen.add(stage.name)

    def stage_reads(self, stage):
        """Regions a stage reads; an empty tuple means the stage reads nothing."""
        return stage.reads

    def stage_writes(self, stage):
        """Regions a stage writes; an empty tuple means the stage writes nothing."""
        return stage.writes

    def validate(self, source, target):
        for regions, descriptors in ((self.reads, source), (self.writes, target)):
            for region in regions:
                if region.matrix_id not in descriptors or not descriptors[
                    region.matrix_id
                ].region.contains(region):
                    raise ValueError("Access plan exceeds matrix bounds")


@dataclass(frozen=True)
class UpdatePlan:
    """Operations lower to target geometry and regions; managers need no opcode."""

    writes: tuple[Region, ...]
    descriptors: tuple[MatrixDescriptor, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "writes", tuple(self.writes))
        object.__setattr__(self, "descriptors", tuple(self.descriptors))
        if (not self.writes and not self.descriptors) or any(
            not isinstance(x, Region) for x in self.writes
        ):
            raise ValueError("An update needs writes or a descriptor change")
        if len({d.matrix_id for d in self.descriptors}) != len(self.descriptors):
            raise ValueError("Duplicate target matrix descriptor")


@dataclass(frozen=True)
class OperationPlan:
    access: AccessPlan
    update: UpdatePlan | None = None

    def __post_init__(self):
        if self.access.writes != (() if self.update is None else self.update.writes):
            raise ValueError("Access and update write sets must match")
