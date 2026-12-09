"""Bounded streaming data movement: gather, sparse updates and append.

These helpers keep peak Host usage at roughly one logical Page regardless of
matrix size. Every helper publishes exactly once, through the existing
Transaction commit path, so a failure leaves the old root untouched.
"""

from __future__ import annotations

import numpy as np

from ..core.descriptor import MatrixDescriptor
from ..core.region import Region


def _validate_axis(axis: int, rank: int) -> int:
    if not isinstance(axis, int) or isinstance(axis, bool):
        raise TypeError("axis must be an integer")
    if not -rank <= axis < rank:
        raise ValueError(f"axis {axis} is out of range for rank {rank}")
    return axis % rank


def stream_gather(source, indices, *, axis: int = 0, page_shape=None):
    """Gather rows/columns by index along ``axis`` with bounded memory.

    At most one output Page is staged at a time; each source row is read as its
    own bounded region. Indices may repeat or be unordered.
    """
    descriptor = source.descriptor()
    rank = descriptor.rank
    axis = _validate_axis(axis, rank)

    index = np.asarray(indices)
    if index.ndim != 1:
        raise ValueError("gather indices must be one-dimensional")
    if not np.issubdtype(index.dtype, np.integer):
        raise TypeError("gather indices must have an integer dtype")
    index = index.astype(np.int64, copy=False)
    if index.size:
        if int(index.min()) < 0:
            raise ValueError("gather indices must be non-negative")
        if int(index.max()) >= descriptor.shape[axis]:
            raise ValueError(
                f"gather index {int(index.max())} is out of bounds for axis {axis}"
            )

    shape = list(descriptor.shape)
    shape[axis] = int(index.size)
    page = tuple(page_shape) if page_shape is not None else descriptor.page_shape
    if len(page) != rank:
        raise ValueError("page_shape rank must match the matrix rank")
    output_descriptor = MatrixDescriptor(
        descriptor.dtype, tuple(shape), page, descriptor.layout
    )

    output = source._runtime.create_empty_matrix(output_descriptor)
    transaction = output.begin_transaction()
    try:
        row_length = max(1, page[axis])
        for start in range(0, index.size, row_length):
            stop = min(start + row_length, index.size)
            for offset, source_index in enumerate(index[start:stop]):
                target_starts = [0] * rank
                target_starts[axis] = start + offset
                target_stops = list(descriptor.shape)
                target_stops[axis] = start + offset + 1
                source_starts = list(target_starts)
                source_starts[axis] = int(source_index)
                source_stops = list(target_stops)
                source_stops[axis] = int(source_index) + 1
                values = source.read(
                    Region(tuple(source_starts), tuple(source_stops))
                )
                transaction.write(
                    Region(tuple(target_starts), tuple(target_stops)), values
                )
        transaction.commit()
    except BaseException:
        transaction.rollback()
        source._runtime.delete_matrix(output)
        raise
    return output


class SparseStreamWriter:
    """Apply sparse (COO) updates chunk by chunk inside one transaction."""

    def __init__(self, handle, *, buffer_entries: int = 65536):
        if not isinstance(buffer_entries, int) or isinstance(buffer_entries, bool):
            raise TypeError("buffer_entries must be an integer")
        if buffer_entries <= 0:
            raise ValueError("buffer_entries must be positive")
        self.handle = handle
        self.buffer_entries = buffer_entries
        self._transaction = None
        self._coordinates = []
        self._values = []
        self._pending = 0
        self._seen = set()
        self._closed = False

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("SparseStreamWriter is closed")

    def extend(self, coordinates, values) -> "SparseStreamWriter":
        self._ensure_open()
        coords = np.asarray(coordinates)
        vals = np.asarray(values)
        descriptor = self.handle.descriptor()
        if coords.ndim != 2 or coords.shape[1] != descriptor.rank:
            raise ValueError(
                f"coordinates must have shape (nnz, {descriptor.rank})"
            )
        if not np.issubdtype(coords.dtype, np.integer):
            raise TypeError("sparse coordinates must have an integer dtype")
        if vals.ndim != 1 or vals.shape[0] != coords.shape[0]:
            raise ValueError("values must be one-dimensional with one entry per coordinate")
        for row in coords:
            coordinate = tuple(int(item) for item in row)
            for axis, (position, limit) in enumerate(
                zip(coordinate, descriptor.shape)
            ):
                if position < 0 or position >= limit:
                    raise IndexError(
                        f"sparse coordinate {coordinate} is out of bounds on axis {axis}"
                    )
            if coordinate in self._seen:
                raise ValueError(f"duplicate sparse coordinate: {coordinate}")
            self._seen.add(coordinate)
        self._coordinates.append(coords)
        self._values.append(vals.astype(np.dtype(descriptor.dtype), copy=True))
        self._pending += coords.shape[0]
        if self._pending >= self.buffer_entries:
            self.flush()
        return self

    def flush(self) -> "SparseStreamWriter":
        self._ensure_open()
        if not self._pending:
            return self
        coordinates = np.concatenate(self._coordinates, axis=0)
        values = np.concatenate(self._values, axis=0)
        self._coordinates.clear()
        self._values.clear()
        self._pending = 0
        transaction = self._transaction
        if transaction is None:
            transaction = self.handle.begin_transaction()
            self._transaction = transaction
        transaction.write_sparse(coordinates, values)
        return self

    def commit(self):
        self._ensure_open()
        self.flush()
        transaction = self._transaction
        self._closed = True
        if transaction is None:
            return None
        return transaction.commit()

    def rollback(self) -> None:
        if self._transaction is not None:
            self._transaction.rollback()
            self._transaction = None
        self._coordinates.clear()
        self._values.clear()
        self._pending = 0
        self._closed = True

    @property
    def pending_entries(self) -> int:
        return self._pending


class AppendStreamWriter:
    """Append fixed-size chunks along one axis inside one transaction."""

    def __init__(self, handle, axis: int, *, chunk_limit_bytes: int = 1 << 20):
        if not isinstance(chunk_limit_bytes, int) or isinstance(chunk_limit_bytes, bool):
            raise TypeError("chunk_limit_bytes must be an integer")
        if chunk_limit_bytes <= 0:
            raise ValueError("chunk_limit_bytes must be positive")
        descriptor = handle.descriptor()
        self.handle = handle
        self.axis = _validate_axis(axis, descriptor.rank)
        self.chunk_limit_bytes = chunk_limit_bytes
        self._transaction = None
        self._chunks = 0
        self._closed = False

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("AppendStreamWriter is closed")

    def extend(self, chunk) -> "AppendStreamWriter":
        self._ensure_open()
        array = np.asarray(chunk)
        descriptor = self.handle.descriptor()
        if array.ndim != descriptor.rank:
            raise ValueError("append chunk rank must match the matrix rank")
        if int(array.nbytes) > self.chunk_limit_bytes:
            raise ValueError(
                f"append chunk uses {array.nbytes} bytes, limit is "
                f"{self.chunk_limit_bytes}"
            )
        transaction = self._transaction
        if transaction is None:
            transaction = self.handle.begin_transaction()
            self._transaction = transaction
        try:
            transaction.append(self.axis, array)
        except BaseException:
            transaction.rollback()
            self._transaction = None
            self._closed = True
            raise
        self._chunks += 1
        return self

    def commit(self):
        self._ensure_open()
        transaction = self._transaction
        self._closed = True
        if transaction is None:
            return None
        return transaction.commit()

    def rollback(self) -> None:
        if self._transaction is not None:
            self._transaction.rollback()
            self._transaction = None
        self._closed = True

    @property
    def appended_chunks(self) -> int:
        return self._chunks
