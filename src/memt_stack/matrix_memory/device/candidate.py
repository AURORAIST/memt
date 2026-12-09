"""Experimental transaction-owned writable full-Page output.

This is intentionally a synchronous, single-stream primitive. A candidate is
not a PageVersion or a cached replica. It consumes the ordinary DevicePool.
The caller must fully initialize the output and must not retain the raw view.
"""

from contextlib import nullcontext

import numpy as np

from .._internal import check_storage_room, host_window
from ..errors import ResourceBudgetExceeded


class DeviceCandidate:
    """One-shot context; single control thread, one active output per transaction."""

    def __init__(self, transaction, coordinate, *, stream=None):
        self._tx = transaction
        self._coordinate = tuple(coordinate)
        self._stream = stream
        self._buffer = None
        self._lease = None
        self._stream_context = None
        self._stream_entered = False
        self._in_scope = False
        self._used = False

    def __enter__(self):
        tx = self._tx
        tx._ensure_open()
        if self._used:
            raise RuntimeError("Device candidate scopes are single-use")
        runtime = tx.runtime
        runtime._ensure_open()
        if runtime.budget is None or runtime.device_residency is None:
            raise RuntimeError("Device candidates require a managed Runtime with DevicePool")
        self._region = tx.descriptor.page_valid_region(self._coordinate)
        self._dtype = np.dtype(tx.descriptor.dtype)
        self._nbytes = self._region.size * self._dtype.itemsize
        # One blocking readback plus byte conversion and packed staging
        # scratch. This is a conservative local admission estimate, not
        # a claim about total process memory or other concurrent operations.
        window = host_window(runtime)
        if 4 * self._nbytes + min(64 << 10, window // 4) > window:
            raise ResourceBudgetExceeded("Device candidate exceeds pageable Host window")
        check_storage_room(runtime, self._nbytes)
        self._pool = runtime.device_pool
        if self._pool.device.startswith("cuda"):
            import torch

            device = torch.device(self._pool.device)
            if self._stream is None:
                self._stream = torch.cuda.current_stream(device)
            if torch.device(self._stream.device) != device:
                raise ValueError("Candidate stream belongs to another device")
            self._stream_context = torch.cuda.stream(self._stream)
        else:
            self._stream_context = nullcontext()
        self._used = True
        tx._device_candidate = self
        try:
            self._buffer = runtime.device_residency.allocate_workspace_buffer(
                self._nbytes, owner="transaction-device-candidate",
                alignment=max(self._dtype.alignment, self._pool.alignment),
            )
            self._lease = self._buffer.lease(owner="transaction-device-candidate")
            self._stream_context.__enter__()
            self._stream_entered = True
            view = self._lease.view(self._dtype.name, self._region.shape)
            self._in_scope = True
            return view
        except BaseException as error:
            tx._device_candidate_failed = True
            try:
                self._leave_stream(error)
            except BaseException as cleanup:
                error.add_note(f"Candidate stream cleanup failed: {cleanup}")
            self._discard_with_note(error)
            raise

    def _leave_stream(self, error=None):
        if self._stream_entered:
            try:
                self._stream_context.__exit__(
                    type(error) if error is not None else None,
                    error, error.__traceback__ if error is not None else None,
                )
            finally:
                self._stream_entered = False

    def _fence(self):
        if self._lease is not None:
            # close(wait=True) also performs the conservative device sync
            # required by DeviceLease if event recording previously failed.
            self._lease.close(wait=True)
            # A failed close may already have marked the lease closed. Retry
            # reap explicitly instead of assuming close() will fence again.
            if self._pool.has_lease(self._lease.lease_id):
                self._pool.reap(wait=True)
            if self._pool.has_lease(self._lease.lease_id):
                raise RuntimeError("Candidate completion is unconfirmed")
            self._lease = None

    def discard(self):
        """Release only after confirmed completion; rollback can retry failures."""
        if self._in_scope:
            raise RuntimeError("Cannot roll back within an active candidate scope")
        self._fence()
        if self._buffer is not None:
            self._buffer.close()
            if self._pool.has_allocation(self._buffer.allocation_id, self._buffer.generation):
                self._pool.reap(wait=True)
            if self._pool.has_allocation(self._buffer.allocation_id, self._buffer.generation):
                raise RuntimeError("Candidate allocation is still owned")
            self._buffer = None
        if self._tx._device_candidate is self:
            self._tx._device_candidate = None

    def _discard_with_note(self, error):
        try:
            self.discard()
        except BaseException as cleanup:
            error.add_note(f"Device candidate cleanup remains owned: {cleanup}")

    def __exit__(self, exc_type, exc, tb):
        tx = self._tx
        if not self._in_scope:
            raise RuntimeError("Device candidate scope is not active")
        self._in_scope = False
        try:
            try:
                # Even when the kernel body raises, queued work must finish.
                self._lease.record_stream(self._stream)
            finally:
                self._leave_stream(exc)
            if exc is not None:
                tx._device_candidate_failed = True
                self._discard_with_note(exc)
                return False
            self._fence()
            check_storage_room(tx.runtime, self._nbytes)
            raw = self._buffer.read()
            payload = np.frombuffer(raw, dtype=self._dtype).reshape(self._region.shape)
            # Exactly one complete physical Page. No read/merge of old bytes.
            # The ordinary packed store owns the candidate extent after put.
            receipt = tx._put_staged_page(self._coordinate, payload)
            if tx._retain_backed_output(self._coordinate, self._buffer, receipt):
                # The manager now owns a new handle to the same allocation.
                # The producer handle is invalidated by the move.
                self._buffer = None
                if tx._device_candidate is self:
                    tx._device_candidate = None
            else:
                self.discard()
        except BaseException as error:
            tx._device_candidate_failed = True
            self._discard_with_note(error)
            if exc is not None:
                exc.add_note(f"Device candidate finalization failed: {error}")
                return False
            raise
        return False
