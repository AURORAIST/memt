"""U3: bind one U2 state grant to a real GMMR DevicePool allocation.

Experimental synchronous window-only adapter, not the full model provider.
The caller owns the Runtime and supplies the complete eligible operation set.
No other code may allocate from this exclusive pool while this adapter is live.
Persistent roots, Host/SSD payloads and model scratch are NOT accounted here.
CPU-test mode measures logical state copies, never real HBM or CUDA throughput.
"""
from contextlib import nullcontext
from dataclasses import dataclass

from ..state_coordination import (
    ZERO,
    AllocationKey,
    Operation,
    PreparedReceipt,
    RetirementReceipt,
    integer,
)


@dataclass(frozen=True)
class WindowRequest:
    operation: Operation
    nbytes: int
    alignment: int

    def __post_init__(self):
        if not isinstance(self.operation, Operation):
            raise TypeError("expected a ready Operation")
        integer(self.nbytes, 1)
        integer(self.alignment, 1)
        if self.alignment & (self.alignment - 1):
            raise ValueError("alignment must be a power of two")


class WindowIO:
    """Synchronous, bounded operations on an already authorized allocation.

    A trusted adapter must not retain a view, enqueue on another stream, or
    bypass these methods. State work units are declared by that adapter, not
    measured GPU time or FLOPs. Copy counts are logical payload traffic only.
    """
    def __init__(self, provider, grant, buffer):
        self._provider, self._grant, self._buffer = provider, grant, buffer
        self._seq = 0
        self._open = True

    def _event(self, index, count, action):
        if not self._open:
            raise RuntimeError("window is no longer authorized")
        integer(count, 1)
        work = list(ZERO)
        work[index] = count
        seq = self._seq
        self._seq += 1
        c = self._provider.coordinator
        if not c.submit(self._grant, seq, work):
            raise RuntimeError("duplicate execution event")
        result = action()
        c.confirm(self._grant, seq, work)
        return result

    def _range(self, size, offset):
        integer(size, 1)
        integer(offset)
        if offset + size > self._buffer.byte_length:
            raise ValueError("operation exceeds authorized window")

    def write(self, payload: bytes, *, offset=0):
        if not isinstance(payload, bytes):
            raise TypeError("write accepts immutable bytes")
        self._range(len(payload), offset)
        index = 1 if self._provider.cuda else 3
        self._event(index, len(payload), lambda: self._buffer.write(payload, offset))

    def read(self, size, *, offset=0):
        self._range(size, offset)
        index = 2 if self._provider.cuda else 3
        return self._event(index, size, lambda: self._buffer.read(size, offset))

    def compute(self, work_units, kernel, *, stream=None):
        """Run a trusted in-window kernel, then confirm its actual lease fence."""
        if not callable(kernel):
            raise TypeError("kernel must be callable")
        provider = self._provider
        context = nullcontext()
        if provider.cuda:
            import torch
            device = torch.device(provider.pool.device)
            stream = torch.cuda.current_stream(device) if stream is None else stream
            if torch.device(stream.device) != device:
                raise ValueError("wrong CUDA stream device")
            context = torch.cuda.stream(stream)
        elif stream is not None:
            raise ValueError("CPU allocator does not accept a CUDA stream")

        def invoke():
            lease = self._buffer.lease(owner="coordinated-kernel")
            provider._lease = lease
            try:
                with context, lease.use_on(stream):
                    if kernel(lease, stream) is not None:
                        raise TypeError("kernel must not return or escape a view")
            finally:
                lease.close(wait=True)
                provider.pool.reap(wait=True)
                if provider.pool.has_lease(lease.lease_id):
                    raise RuntimeError("kernel retirement unconfirmed")
                provider._lease = None
        self._event(0, work_units, invoke)


class MatrixMemoryWindowProvider:
    """Exclusive, single-window provider; real allocation and retirement evidence.

    Fail closed on unknown work/retirement, retain the actual buffer and claim,
    and require an explicit worker recovery. No automatic re-execution.
    """
    def __init__(self, runtime, coordinator, *, provider_id="matrix-memory-window", residency=None):
        from memt_stack.matrix_memory import Runtime
        if not isinstance(runtime, Runtime) or runtime.device_pool is None:
            raise TypeError("managed GMMR Runtime required")
        self.runtime, self.coordinator = runtime, coordinator
        self.pool = runtime.device_pool
        self.provider_id = provider_id
        self.cuda = self.pool.device.startswith("cuda")
        self.residency = residency
        if (residency is not None and (residency.runtime is not runtime
                or residency.coordinator is not coordinator)):
            raise ValueError("wrong residency authority")
        if (coordinator.physical.budgets.get("hbm") != self.pool.capacity_bytes
                or (residency is None and (self.pool.stats().allocated_bytes or runtime.retain_backed_outputs))):
            raise ValueError("exclusive empty DevicePool and matching window budget required")
        self._buffer = self._lease = self._window = None
        self._busy = False
        from threading import Lock
        self._lock = Lock()

    def run(self, requests, execute, *, revalidate):
        """Select one complete eligible set; execute only the selected request.

        execute receives (selected Operation, WindowIO), returns an ordinary
        host result. It must use only the WindowIO methods for managed work.
        Returns (Operation, host_result, CostReceipt), or None for no work.
        A failed preflight must not launch a kernel or refund an unknown extent.
        """
        from memt_stack.inference.runtime.tenancy import TenantQuotaError
        from memt_stack.matrix_memory.errors import DeviceOutOfMemory
        from memt_stack.matrix_memory.planning.batch.completion import ProtectedWindow
        if not callable(revalidate):
            raise TypeError("trusted snapshot revalidation callback required")
        c = self.coordinator
        with self._lock:
            if self._busy or self._buffer is not None:
                raise RuntimeError("provider already owns a window")
            self._busy = True
        try:
            if self.residency is not None:
                self.residency.assert_tracked()
            elif self.pool.stats().allocated_bytes:
                raise RuntimeError("untracked DevicePool allocation")
            candidates = {}
            for request in requests:
                if len(candidates) >= c.max_candidates:
                    raise ValueError("candidate budget exhausted")
                if not isinstance(request, WindowRequest):
                    raise TypeError("expected WindowRequest")
                op = request.operation
                if op.owner.provider != self.provider_id or op in candidates:
                    raise ValueError("wrong provider or duplicate operation")
                if request.nbytes > self.pool.capacity_bytes:
                    raise ValueError("window exceeds physical pool")
                candidates[op] = request
            op = c.choose(candidates)
            if op is None:
                return None
            req = candidates[op]
            while True:
                try:
                    claim = c.physical.reserve(op.owner, "hbm", req.nbytes)
                except TenantQuotaError:
                    if self.residency is not None and self.residency.reclaim_one(op.owner.tenant):
                        continue
                    c.abandon(op)
                    raise
                except BaseException:
                    c.abandon(op)
                    raise
                c.physical.begin_prepare(claim)
                try:
                    self._window = ProtectedWindow(self.runtime, req.nbytes,
                                                   alignment=req.alignment, optional=True)
                    self._buffer = self._window.buffer
                    break
                except DeviceOutOfMemory:
                    c.physical.cancel(claim, confirmed_no_allocation=True)
                    if self.residency is not None and self.residency.reclaim_one(
                        op.owner.tenant, own_only=False,
                    ):
                        continue
                    c.abandon(op)
                    raise
                except BaseException:
                    c.physical.uncertain(claim)
                    raise
            buf = self._buffer
            key = AllocationKey("hbm", self.pool.pool_id, buf.allocation_id, buf.generation)
            try:
                if not self.pool.has_allocation(buf.allocation_id, buf.generation):
                    raise RuntimeError("prepared allocation missing")
                c.physical.materialize(PreparedReceipt(claim, op.owner, key, buf.byte_length))
            except BaseException:
                c.physical.uncertain(claim)
                raise
            try:
                # Read-only snapshot check after the real allocation.
                grant = c.authorize(op, (claim,), revalidated=revalidate(op))
            except BaseException:
                try:
                    c.physical.request_retirement(claim)
                    self._retire(claim, op.owner, key)
                    c.abandon(op)
                except BaseException:
                    if self._buffer is not None:
                        c.physical.uncertain(claim)
                    raise
                raise
            try:
                c.start(grant)
            except BaseException:
                # Start was not consumed; compensate only an authorized or
                # already cancelled pre-start grant.
                if c.snapshot()["state"] == "authorized":
                    c.cancel(grant)
                if c.snapshot()["state"] == "retiring":
                    self._retire(claim, op.owner, key)
                    c.settle(grant)
                raise
            io = WindowIO(self, grant, buf)
            try:
                result = execute(op, io)
                io._open = False
                if self._lease is not None:
                    raise RuntimeError("lease still active")
                c.finish(grant, fenced=True)
                self._retire(claim, op.owner, key)
                return op, result, c.settle(grant)
            except BaseException:
                io._open = False
                c.unknown(grant)
                raise
        finally:
            with self._lock:
                self._busy = False

    def _retire(self, claim, owner, key):
        self._window.close()
        self.pool.reap(wait=True)
        if self.pool.has_allocation(key.extent, key.generation):
            raise RuntimeError("allocation retirement unconfirmed")
        self.coordinator.physical.retire(RetirementReceipt(claim, owner, key, True))
        self._buffer = self._window = None

    def close_failed_window(self):
        """Fence and dispose of a failed window; never refund unknown work.

        The coordinator remains frozen with its conservative claim. Worker
        recovery must rebuild accounting before allowing new work.
        """
        with self._lock:
            if self._busy or not self.coordinator.snapshot()["frozen"]:
                raise RuntimeError("no failed provider window to recover")
            if self._lease is not None:
                self._lease.close(wait=True)
                self.pool.reap(wait=True)
                if self.pool.has_lease(self._lease.lease_id):
                    raise RuntimeError("unknown lease")
                self._lease = None
            if self._buffer is not None:
                self.pool._synchronize_device_after_event_error()
                self._window.close()
                self.pool.reap(wait=True)
                if self.pool.has_allocation(self._buffer.allocation_id, self._buffer.generation):
                    raise RuntimeError("unknown allocation")
                self._buffer = self._window = None
