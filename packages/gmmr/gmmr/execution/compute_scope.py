"""Experimental layer-scoped managed scratch and external CUDA admission.

Managed scratch uses DevicePool allocations, not a second CUDA allocator.
External CUDA admission is a caller-declared envelope and boundary check,
not an allocation interceptor or a hard whole-process GPU limit.
"""

from dataclasses import dataclass
from math import prod

import numpy as np

from ..errors import ResourceBudgetExceeded



def _add_cleanup_note(error, message):
    """Attach cleanup context without requiring Python 3.11's BaseException.add_note."""
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(message)
        return
    notes = getattr(error, "__notes__", None)
    if notes is None:
        try:
            error.__notes__ = [message]
        except (AttributeError, TypeError):
            error.args = (*error.args, message)
    else:
        notes.append(message)


@dataclass(frozen=True)
class ScratchSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Scratch name must be nonempty")
        try:
            shape = tuple(self.shape)
        except TypeError as exc:
            raise ValueError("Scratch shape must have positive integer dimensions") from exc
        if not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("Scratch shape must have positive integer dimensions")
        object.__setattr__(self, "shape", shape)
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError("Scratch dtype must be a nonempty string")
        if self.dtype != "bfloat16":
            try:
                dtype = np.dtype(self.dtype)
            except (TypeError, ValueError) as exc:
                raise ValueError("Scratch requires a primitive numeric dtype") from exc
            if dtype.kind not in "biufc":
                raise ValueError("Scratch requires a primitive numeric dtype")

    @property
    def itemsize(self):
        return 2 if self.dtype == "bfloat16" else np.dtype(self.dtype).itemsize

    @property
    def alignment(self):
        return 2 if self.dtype == "bfloat16" else np.dtype(self.dtype).alignment

    @property
    def nbytes(self):
        return prod(self.shape) * self.itemsize


@dataclass(frozen=True)
class ScratchLifetime:
    """Inclusive first/last phase of a named, single-stream scratch value."""
    name: str
    first: int
    last: int

    def __post_init__(self):
        if (
            not isinstance(self.name, str) or not self.name
            or type(self.first) is not int or type(self.last) is not int
            or not 0 <= self.first <= self.last
        ):
            raise ValueError("Invalid scratch lifetime")


@dataclass(frozen=True)
class ScratchPlacement:
    name: str
    offset: int
    nbytes: int
    first: int
    last: int


@dataclass(frozen=True)
class ScratchLifetimePlan:
    placements: tuple[ScratchPlacement, ...]
    arena_bytes: int
    alignment: int
    unshared_bytes: int
    peak_live_bytes: int

    @classmethod
    def build(cls, specs, lifetimes, *, alignment):
        """Deterministic aligned slot reuse; not an optimal packing solver."""
        specs, lifetimes = tuple(specs), tuple(lifetimes)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Alignment must be a positive power of two")
        if any(not isinstance(s, ScratchSpec) for s in specs):
            raise TypeError("Expected ScratchSpec values")
        if any(not isinstance(l, ScratchLifetime) for l in lifetimes):
            raise TypeError("Expected ScratchLifetime values")
        by_name = {s.name: s for s in specs}
        life = {l.name: l for l in lifetimes}
        if len(by_name) != len(specs) or len(life) != len(lifetimes) or set(by_name) != set(life):
            raise ValueError("Exactly one lifetime is required per scratch name")
        alignment = max((alignment, *(s.alignment for s in specs)))

        def rounded(n):
            return (n + alignment - 1) // alignment * alignment

        # First and last are inclusive. Equal endpoints conflict. Slots may
        # grow while planning; no physical address is assigned until the end.
        slots = []
        assignment = {}
        events = {}
        for l in sorted(lifetimes, key=lambda l: (l.first, l.last, l.name)):
            size = rounded(by_name[l.name].nbytes)
            available = [i for i, (_, end) in enumerate(slots) if end < l.first]
            if available:
                i = min(available, key=lambda i: (
                    max(0, size - slots[i][0]), max(size, slots[i][0]), i
                ))
                slots[i] = (max(size, slots[i][0]), l.last)
            else:
                i = len(slots)
                slots.append((size, l.last))
            assignment[l.name] = i
            n = by_name[l.name].nbytes
            events[l.first] = events.get(l.first, 0) + n
            events[l.last + 1] = events.get(l.last + 1, 0) - n
        offsets, total = [], 0
        for size, _ in slots:
            offsets.append(total)
            total += size
        live = peak = 0
        for phase in sorted(events):
            live += events[phase]
            peak = max(peak, live)
        return cls(
            tuple(ScratchPlacement(s.name, offsets[assignment[s.name]], s.nbytes,
                                   life[s.name].first, life[s.name].last) for s in specs),
            total, alignment, sum(rounded(s.nbytes) for s in specs), peak,
        )


@dataclass(frozen=True)
class ExternalCudaEnvelope:
    """Allocator-reserved limit including model, pool and allocator cache.

    incremental_bytes is a conservative caller declaration for all external
    allocations during this scope, including escaped residuals. Unknown
    vendor workspace must be included by the caller; this is not inferred.
    """
    reserved_limit_bytes: int
    incremental_bytes: int

    def __post_init__(self):
        if (
            type(self.reserved_limit_bytes) is not int
            or type(self.incremental_bytes) is not int
            or self.reserved_limit_bytes <= 0
            or not 0 <= self.incremental_bytes <= self.reserved_limit_bytes
        ):
            raise ValueError("Invalid external CUDA envelope")


@dataclass(frozen=True)
class ComputeAdmission:
    scratch_bytes: int
    scratch_aligned_upper_bytes: int
    page_working_bytes: int
    managed_working_upper_bytes: int
    external_incremental_bytes: int | None
    reserved_before_bytes: int | None


class DeviceComputeScope:
    """One serial layer's borrowed scratch, retained until its stream fences.

    The caller must serialize direct device/transaction operations and must
    not retain scratch views or dispatch them to a different stream.
    page_working_bytes is an advisory upper estimate of concurrently needed
    input/output/workspace allocations, including alignment. Allocations
    still use the normal bounded allocator and can fail due to fragmentation
    or other owners. Only one such scope per Runtime is supported.
    """

    def __init__(self, runtime, specs, *, page_working_bytes, stream=None, external=None,
                 lifetimes=None):
        if type(page_working_bytes) is not int or page_working_bytes < 0:
            raise ValueError("page_working_bytes must be a nonnegative integer")
        if external is not None and not isinstance(external, ExternalCudaEnvelope):
            raise TypeError("external must be an ExternalCudaEnvelope")
        self.runtime = runtime
        self.specs = tuple(specs)
        if any(not isinstance(s, ScratchSpec) for s in self.specs):
            raise TypeError("Expected ScratchSpec values")
        if len({s.name for s in self.specs}) != len(self.specs):
            raise ValueError("Duplicate scratch name")
        self.lifetimes = None if lifetimes is None else tuple(lifetimes)
        self.lifetime_plan = None
        self._placements = {}
        self._spec_by_name = {s.name: s for s in self.specs}
        self._phase = 0
        self.page_working_bytes = page_working_bytes
        self.stream = stream
        self.external = external
        self._owners = []
        self._views = {}
        self._used = False
        self._active = False
        self._torch = None
        self._device = None
        self.admission = None
        self.reserved_after_bytes = None

    def _observe_entry(self):
        if self.external is None:
            return None
        torch = self._torch
        reserved = int(torch.cuda.memory_reserved(self._device))
        free, _ = torch.cuda.mem_get_info(self._device)
        extra = self.external.incremental_bytes
        # memory_reserved already includes the preallocated DevicePool.
        # Do not add its logical capacity again.
        if reserved + extra > self.external.reserved_limit_bytes:
            raise ResourceBudgetExceeded("Declared external CUDA envelope exceeds allocator-reserved limit")
        if extra > free:
            raise ResourceBudgetExceeded("Declared external CUDA growth exceeds observed free device memory")
        return reserved

    def open(self):
        rt = self.runtime
        with rt._execution_lock:
            rt._ensure_open()
            if self._used or rt._compute_scope is not None:
                raise RuntimeError("Only one active, single-use compute scope is allowed")
            if rt.budget is None or rt.device_residency is None:
                raise ValueError("Managed compute scope requires a budgeted DevicePool")
            self._used = True
            pool = rt.device_pool
            cuda = pool.device.startswith("cuda")
            if cuda:
                import torch
                self._torch = torch
                self._device = torch.device(pool.device)
                current = torch.cuda.current_stream(self._device)
                self.stream = current if self.stream is None else self.stream
                if self.stream != current:
                    raise ValueError("Compute scope must use the caller's current stream")
            elif self.external is not None or self.stream is not None:
                raise ValueError("CUDA envelope/stream requires CUDA")
            if not cuda and any(s.dtype == "bfloat16" for s in self.specs):
                raise ValueError("BF16 scratch requires the CUDA backend")
            allocation_specs = self.specs
            scratch = sum(s.nbytes for s in self.specs)
            aligned = sum(s.nbytes + max(pool.alignment, s.alignment) - 1 for s in self.specs)
            if self.lifetimes is not None:
                self.lifetime_plan = ScratchLifetimePlan.build(
                    self.specs, self.lifetimes, alignment=pool.alignment)
                self._placements = {p.name: p for p in self.lifetime_plan.placements}
                scratch = self.lifetime_plan.arena_bytes
                aligned = scratch + (self.lifetime_plan.alignment - 1 if scratch else 0)
                allocation_specs = (ScratchSpec("__scratch_arena", "uint8", (scratch,)),) if scratch else ()
            total = aligned + self.page_working_bytes
            if total > pool.capacity_bytes:
                raise ResourceBudgetExceeded("Layer scratch and page working set exceed DevicePool")
            before = self._observe_entry()
            self.admission = ComputeAdmission(
                scratch, aligned, self.page_working_bytes, total,
                None if self.external is None else self.external.incremental_bytes, before,
            )
            # Publish owner before allocation; close() can retry a failed
            # fence or release without dropping the final ownership token.
            with rt._metadata_lock:
                rt._ensure_open()
                rt._compute_scope = self
            self._active = True
            try:
                for spec in allocation_specs:
                    buffer = rt.device_residency.allocate_workspace_buffer(
                        spec.nbytes,
                        alignment=(self.lifetime_plan.alignment if self.lifetime_plan is not None
                                   else spec.alignment),
                        owner="compute:" + spec.name)
                    self._owners.append([buffer, None])
                    lease = buffer.lease(owner="compute:" + spec.name)
                    self._owners[-1][1] = lease
                    if self.lifetime_plan is None:
                        self._views[spec.name] = lease.view(spec.dtype, spec.shape)
                return self
            except BaseException as error:
                try:
                    self.close()
                except BaseException as cleanup:
                    _add_cleanup_note(error, f"Compute scope cleanup remains owned: {cleanup}")
                raise

    def _check_stream(self):
        if self._torch is not None and self._torch.cuda.current_stream(self._device) != self.stream:
            raise RuntimeError("Scratch lifetime requires the owning compute stream")

    def advance(self, phase):
        """Declare all previous-phase uses submitted; same-stream order suffices.

        Borrowed views must no longer be used after their declared last phase.
        Retaining a raw NumPy/Torch view is not mechanically preventable.
        """
        if not self._active or self.lifetime_plan is None:
            raise RuntimeError("No active scratch lifetime plan")
        self._check_stream()
        if type(phase) is not int or phase < self._phase:
            raise ValueError("Scratch phases must advance monotonically")
        self._phase = phase

    def view(self, name):
        if not self._active:
            raise RuntimeError("Compute scope is not active")
        if self.lifetime_plan is None:
            return self._views[name]
        self._check_stream()
        place = self._placements[name]
        if not place.first <= self._phase <= place.last:
            raise RuntimeError(f"Scratch {name} is not live in phase {self._phase}")
        spec = self._spec_by_name[name]
        return self._owners[0][1].view(spec.dtype, spec.shape, relative_offset=place.offset)

    def check_external(self):
        """Boundary observation, not a measurement of transient peak."""
        if self.external is not None:
            self.reserved_after_bytes = int(self._torch.cuda.memory_reserved(self._device))
            if self.reserved_after_bytes > self.external.reserved_limit_bytes:
                raise ResourceBudgetExceeded("Observed CUDA allocator reservation exceeds declared limit")
            if self.reserved_after_bytes - self.admission.reserved_before_bytes > self.external.incremental_bytes:
                raise ResourceBudgetExceeded("Observed CUDA reservation growth exceeds declared increment")

    def close(self):
        if not self._active:
            return
        rt = self.runtime
        with rt._execution_lock:
            # Synchronize before relinquishing ANY scratch: raw Torch views
            # can have been used even when a model operation raised.
            if self.stream is not None:
                self.stream.synchronize()
            self._views.clear()
            while self._owners:
                buffer, lease = self._owners[-1]
                if lease is not None:
                    lease.close(wait=True)
                buffer.close()
                rt.device_residency.reap(wait=True)
                if rt.device_pool.has_allocation(buffer.allocation_id, buffer.generation):
                    raise RuntimeError("Compute scratch allocation still owned")
                self._owners.pop()
            with rt._metadata_lock:
                if rt._compute_scope is not self:
                    raise RuntimeError("Compute scope ownership mismatch")
                rt._compute_scope = None
            self._active = False

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            try:
                self.check_external()
            except BaseException as error:
                try:
                    self.close()
                except BaseException as cleanup:
                    _add_cleanup_note(error, f"Compute scope cleanup remains owned: {cleanup}")
                raise
            self.close()
        else:
            try:
                self.close()
            except BaseException as cleanup:
                _add_cleanup_note(exc, f"Compute scope cleanup remains owned: {cleanup}")
        return False
