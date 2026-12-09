"""Dynamic update extension of the existing OperatorDescriptor SPI.

Source 0 is the destination's frozen base; additional sources follow in
declared order. All output Pages must be independent and fully initialized.
"""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..core.descriptor import MatrixDescriptor
from ..execution.page_output_plan import PageOutputDecomposition
from ..planning.tile_scratch import TileScratch
from ..planning.update_compiler import UpdateSpec
from .contract import OperatorDescriptor


@runtime_checkable
class UpdateOperator(Protocol):
    """Factory product for OperatorDescriptor(kind="update").

    describe_update is pure and uses only immutable descriptors and request
    data owned by the factory product. It must not allocate device buffers.
    kernel writes the full candidate Page and returns None.
    """
    def describe_update(self, base: MatrixDescriptor,
                        sources: tuple[MatrixDescriptor, ...]) -> UpdateSpec: ...

    @property
    def policy(self) -> PageOutputDecomposition: ...

    def kernel(self, inputs, output, workspace, tile, stream, transition, *scope): ...


@dataclass(frozen=True)
class UpdateExecutionOptions:
    schedule: str = "fifo"
    ready_window: int = 8
    pipeline_depth: int = 1
    scratch: TileScratch | None = None
    protected_window: bool = False
    window_authority: object | None = None

    def __post_init__(self):
        if type(self.protected_window) is not bool:
            raise ValueError("protected_window must be bool")
        if self.window_authority is not None and (
            not self.protected_window or self.pipeline_depth != 1 or self.schedule != "fifo"
        ):
            raise ValueError("coordinated window requires protected FIFO depth one")
        if self.protected_window and self.scratch is not None:
            raise ValueError("protected window does not support named scratch")
        if self.schedule not in ("fifo", "vabp", "ve-vabp"):
            raise ValueError("invalid update schedule")
        if type(self.ready_window) is not int or self.ready_window <= 0:
            raise ValueError("ready_window must be positive")
        if type(self.pipeline_depth) is not int or self.pipeline_depth not in (1, 2):
            raise ValueError("pipeline_depth must be 1 or 2")
        if self.scratch is not None and (
            not isinstance(self.scratch, TileScratch) or self.pipeline_depth != 2
        ):
            raise ValueError("named scratch requires a TileScratch and depth 2")


class BoundedUpdatePolicy:
    """Enforce declared workspace ceiling and forward physical read semantics."""
    def __init__(self, policy, resource):
        self.policy = policy
        self.resource = resource
        self._scratch_bytes = 0
        if not all(callable(getattr(policy, name, None)) for name in
                   ("validate_output", "read_regions", "workspace_bytes")):
            raise TypeError("update policy must implement PageOutputDecomposition")

    def validate_output(self, descriptor):
        self.policy.validate_output(descriptor)

    def read_regions(self, output):
        return self.policy.read_regions(output)

    def workspace_bytes(self, output):
        actual = self.policy.workspace_bytes(output)
        if type(actual) is not int or actual < 0:
            raise ValueError("invalid update workspace")
        if actual > self.resource.workspace_for(output.shape):
            raise ValueError("update workspace exceeds declared ResourceProfile")
        return actual

    def bind_scratch(self, scratch, alignment):
        """Charge named scratch including worst-case arena alignment padding."""
        from ..execution.compute_scope import ScratchLifetimePlan
        self._scratch_bytes = 0
        if scratch is not None:
            layout = ScratchLifetimePlan.build(scratch.specs, scratch.lifetimes, alignment=alignment)
            self._scratch_bytes = layout.arena_bytes + layout.alignment - 1

    def validate_tile(self, tile):
        if tile.workspace_bytes + self._scratch_bytes > self.resource.workspace_for(tile.output.shape):
            raise ValueError("combined workspace and named scratch exceed ResourceProfile")
        if tile.input_bytes + tile.output_bytes + tile.workspace_bytes + self._scratch_bytes > self.resource.max_tile_bytes:
            raise ValueError("update Tile exceeds declared ResourceProfile")

    def __getattr__(self, name):
        # Optional reverse locator, absent by default so normal fallback works.
        if name == "consumers_of":
            return getattr(self.policy, name)
        raise AttributeError(name)


def build_update_operator(descriptor, base, extra_descriptors):
    """Instantiate and validate one update without binding or running it."""
    if not isinstance(descriptor, OperatorDescriptor) or descriptor.kind != "update":
        raise TypeError("expected update OperatorDescriptor")
    extra = tuple(extra_descriptors)
    if descriptor.input_count != len(extra) + 1:
        raise ValueError("update input_count includes the destination base")
    if not isinstance(base, MatrixDescriptor) or any(
        not isinstance(d, MatrixDescriptor) for d in extra
    ):
        raise TypeError("expected immutable MatrixDescriptor inputs")
    operation = descriptor.build()
    if not isinstance(operation, UpdateOperator):
        raise TypeError("update factory must implement UpdateOperator")
    spec = operation.describe_update(base, extra)
    if not isinstance(spec, UpdateSpec):
        raise TypeError("describe_update must return UpdateSpec")
    return spec, BoundedUpdatePolicy(operation.policy, descriptor.resource), operation.kernel
