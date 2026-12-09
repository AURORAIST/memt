"""Two independent test algorithms; neither knows physical pages or segments."""

from dataclasses import dataclass

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region
from memt_stack.inference.runtime.matrix.plans import (
    AccessPlan,
    ExecutionMode,
    ExecutionStage,
    OperationPlan,
    UpdatePlan,
)


class FixedMatrixAdapter:
    def __init__(self, descriptors):
        self.contract = MemoryContract(
            tuple(descriptors),
            CompatibilityDescriptor(
                "fixed-matrix",
                "dense-fp32-v1",
                "replace-v1",
                (("algorithm", "fixed-replace-v1"),),
            ),
        )

    def plan(self, descriptors, request):
        if request is None:
            reads = tuple(d.region for d in descriptors.values())
            return OperationPlan(
                AccessPlan(
                    reads=reads,
                    scratch_bytes=sum(d.nbytes for d in descriptors.values()),
                )
            )
        if set(request) != set(descriptors):
            raise ValueError("Replacement must cover the matrix collection")
        writes = tuple(d.region for d in descriptors.values())
        return OperationPlan(AccessPlan(writes=writes), UpdatePlan(writes))

    def execute(self, bindings, request):
        if request is None:
            return {
                region.matrix_id: bindings.read(region).sum().item()
                for region in bindings.access.reads
            }
        for region in bindings.access.writes:
            bindings.write(region, request[region.matrix_id])


@dataclass(frozen=True)
class LocalUpdate:
    region: Region
    value: object


@dataclass(frozen=True)
class SparseUpdate:
    coordinates: tuple[tuple[int, int], ...]
    values: object


@dataclass(frozen=True)
class Append:
    axis: int
    value: object


@dataclass(frozen=True)
class Shrink:
    shape: tuple[int, int]


class DynamicMatrixAdapter:
    def __init__(self, shape=(4, 4), tile_shape=(2, 2)):
        self.contract = MemoryContract(
            (MatrixDescriptor("matrix", shape, tile_shape),),
            CompatibilityDescriptor(
                "dynamic-matrix",
                "dense-fp32-v1",
                "region-assignment-v1",
                (("algorithm", "coordinate-writes-v1"),),
            ),
        )

    def plan(self, descriptors, request):
        old = descriptors["matrix"]
        changed = ()
        if isinstance(request, LocalUpdate):
            writes = (request.region,)
        elif isinstance(request, SparseUpdate):
            writes = tuple(
                Region("matrix", r, r + 1, c, c + 1) for r, c in request.coordinates
            )
        elif isinstance(request, Append):
            rows, columns = old.shape
            if request.axis == 0 and request.value.shape[1] == columns:
                new = old.resized((rows + request.value.shape[0], columns))
                writes = (Region("matrix", rows, new.shape[0], 0, columns),)
            elif request.axis == 1 and request.value.shape[0] == rows:
                new = old.resized((rows, columns + request.value.shape[1]))
                writes = (Region("matrix", 0, rows, columns, new.shape[1]),)
            else:
                raise ValueError("Append shape does not match the retained dimension")
            changed = (new,)
        elif isinstance(request, Shrink):
            if any(a > b for a, b in zip(request.shape, old.shape, strict=True)):
                raise ValueError("Shrink cannot introduce coordinates")
            writes, changed = (), (old.resized(request.shape),)
        else:
            raise ValueError("Unsupported test update")
        return OperationPlan(AccessPlan(writes=writes), UpdatePlan(writes, changed))

    def execute(self, bindings, request):
        if isinstance(request, SparseUpdate):
            bindings.write_sparse("matrix", request.coordinates, request.values)
        elif not isinstance(request, Shrink):
            bindings.write(bindings.access.writes[0], request.value)


class StreamingMatrixAdapter:
    """TILED adapter: writes the matrix in horizontal stripes, each stage a
    bounded window. Each stage after the first reads the previous stripe from
    the candidate, exercising dependency ordering and candidate visibility.

    Request shape: ``{"target": tensor, "window_bytes": int (optional override),
    "fail_at": stage_name (optional)}``.
    """

    def __init__(self, shape=(8, 8), tile_shape=(2, 2), stripe_rows=2):
        self.shape = tuple(shape)
        self.tile_shape = tuple(tile_shape)
        self.stripe_rows = stripe_rows
        self.descriptor = MatrixDescriptor("matrix", self.shape, self.tile_shape)
        self.stripe_bytes = stripe_rows * self.shape[1] * 4
        self.contract = MemoryContract(
            (self.descriptor,),
            CompatibilityDescriptor(
                "streaming-matrix",
                "dense-fp32-v1",
                "replace-v1",
                (("algorithm", "tiled-replace-v1"),),
            ),
            modes=(ExecutionMode.FULL_WORKING_SET, ExecutionMode.TILED),
        )
        self.order = []
        self.observed = {}
        self._fail_at = None

    def plan(self, descriptors, request):
        if request is None:
            return OperationPlan(
                AccessPlan(
                    reads=(self.descriptor.region,),
                    scratch_bytes=self.descriptor.nbytes,
                )
            )
        self._fail_at = request.get("fail_at")
        self.order = []
        self.observed = {}
        rows = self.shape[0]
        stripes, stages, prev_name, prev_stripe = [], [], None, None
        for r0 in range(0, rows, self.stripe_rows):
            r1 = min(r0 + self.stripe_rows, rows)
            stripe = Region("matrix", r0, r1, 0, self.shape[1])
            stripes.append(stripe)
            reads = () if prev_stripe is None else (prev_stripe,)
            stages.append(
                ExecutionStage(
                    f"s{r0}",
                    (prev_name,) if prev_name else (),
                    reads=reads,
                    writes=(stripe,),
                )
            )
            prev_name, prev_stripe = stages[-1].name, stripe
        window_bytes = request.get("window_bytes", self.stripe_bytes * 2)
        return OperationPlan(
            AccessPlan(
                reads=tuple(r for s in stages for r in s.reads),
                writes=tuple(stripes),
                stages=tuple(stages),
                scratch_bytes=self.stripe_bytes,
                mode=ExecutionMode.TILED,
                window_bytes=window_bytes,
            ),
            UpdatePlan(tuple(stripes)),
        )

    def execute(self, bindings, request):
        # Full-working-set fallback: write the whole target in one shot.
        if request is not None:
            bindings.write(self.descriptor.region, request["target"])

    def execute_stage(self, bindings, request, stage):
        if stage.name == self._fail_at:
            raise RuntimeError(f"injected failure at stage {stage.name}")
        self.order.append(stage.name)
        if stage.depends_on:
            prev_stripe = stage.reads[0]
            self.observed[stage.name] = bindings.read_candidate(prev_stripe).clone()
        stripe = stage.writes[0]
        value = request["target"][stripe.row_start : stripe.row_stop, :]
        bindings.write(stripe, value)
        bindings.mark_written()
