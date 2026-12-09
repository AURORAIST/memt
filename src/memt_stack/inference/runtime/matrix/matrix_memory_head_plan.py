"""R2b: legal head-aligned full-output-Page declaration for MemT.

This does not launch kernels. The R1 live execution path remains unchanged.
"""


class HeadPagePolicy:
    """One entire K x V FP32 head per physical Page of the flat slot.

    The workspace callback must account for all managed scratch that remains
    live with the head, including shared inputs and output accumulation as
    appropriate. The adapter must separately establish numerical conformance.
    """

    def __init__(self, backend, workspace_for_head):
        if not callable(workspace_for_head):
            raise TypeError("An explicit workspace bound callback is required")
        self._descriptor = backend.descriptor
        self._heads = dict(backend._heads)
        self._workspace = workspace_for_head
        self._by_start = {head.start: (mid, head) for mid, head in self._heads.items()}
        self.validate_output(self._descriptor)

    def validate_output(self, descriptor):
        if descriptor != self._descriptor:
            raise ValueError("Head plan cannot change slot geometry or layout")
        if descriptor.rank != 1 or descriptor.dtype != "float32":
            raise ValueError("Expected the R1 flat FP32 state layout")
        shapes = {(h.rows, h.columns) for h in self._heads.values()}
        if len(shapes) != 1:
            raise ValueError("R2 head plan requires uniform head geometry")
        rows, columns = next(iter(shapes))
        size = rows * columns
        if (
            descriptor.page_shape != (size,)
            or descriptor.shape != (size * len(self._heads),)
            or set(self._by_start) != set(range(0, descriptor.shape[0], size))
        ):
            raise ValueError("Every physical Page must cover exactly one complete head")

    def head_for(self, output):
        if output.rank != 1 or output.starts[0] not in self._by_start:
            raise ValueError("Output is not a head-aligned region")
        matrix_id, head = self._by_start[output.starts[0]]
        if output.size != head.rows * head.columns:
            raise ValueError("Output must cover one complete head")
        return matrix_id, (head.rows, head.columns)

    def read_regions(self, output):
        from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion

        self.head_for(output)
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        matrix_id, shape = self.head_for(output)
        size = self._workspace(matrix_id, shape)
        if type(size) is not int or size < 0:
            raise ValueError("Workspace bound must be a nonnegative integer")
        return size


def build_head_commit_plan(backend, source_slot, source_snapshot, target_slot,
                           target_transaction, *, workspace_for_head):
    """Bind a real source Snapshot and destination transaction to an R2b plan.

    Caller owns the snapshot and transaction and must keep both open.
    This is a full-slot state-update plan, not the read residual or projection
    plan; it does not claim those other phases fit the DevicePool.
    """
    from memt_stack.matrix_memory.execution.page_output_plan import BoundSource, PageOutputPlan

    source = backend._slot(source_slot).handle
    target = backend._slot(target_slot).handle
    target_transaction._ensure_open()
    if target_transaction.runtime is not backend.runtime or target_transaction.object_id != target.object_id:
        raise ValueError("Transaction does not belong to the target slot")
    if source.descriptor(source_snapshot) != backend.descriptor:
        raise ValueError("Source snapshot has an incompatible physical layout")
    if source_slot == target_slot and source_snapshot.manifest_id != target_transaction.base_snapshot.manifest_id:
        raise ValueError("Same-slot update must use its transaction base Snapshot")
    policy = HeadPagePolicy(backend, workspace_for_head)
    return PageOutputPlan(
        backend.runtime, (BoundSource(source, source_snapshot),),
        target_transaction.descriptor, policy,
    )
