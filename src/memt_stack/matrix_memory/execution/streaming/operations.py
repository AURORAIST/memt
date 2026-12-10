# 内置流式算子：逐 Tile 的仿射、加法、stencil 与求和归约。

from __future__ import annotations

from math import isfinite, prod

import numpy as np

from ...errors import StreamingPlanError
from .plan import HaloRegion, TileAccess


def _array_dtype(array):
    return np.dtype(str(array.dtype).removeprefix("torch."))


def _map_dtype(*dtypes):
    dtype = np.result_type(*dtypes)
    if dtype == np.dtype("float16"):
        return np.dtype("float32")
    return dtype


def _max_page_elements(descriptor):
    return prod(min(dim, page) for dim, page in zip(descriptor.shape, descriptor.page_shape))


def _typed_workspace_bytes(descriptor, dtype, cuda_alignment):
    elements = _max_page_elements(descriptor)
    if not elements or dtype == descriptor.dtype:
        return 0
    padding = 0 if cuda_alignment is None else max(0, dtype.itemsize - cuda_alignment)
    return elements * dtype.itemsize + padding


def _typed_tile(array, workspace, dtype):
    if _array_dtype(array) == dtype:
        return array
    size = prod(array.shape) * dtype.itemsize
    if workspace is None:
        raise ValueError(f"computation requires {size} bytes of declared workspace")
    if isinstance(workspace, np.ndarray):
        return workspace[:size].view(dtype).reshape(array.shape)
    import torch

    offset = -workspace.data_ptr() % dtype.itemsize
    raw = workspace[offset:offset + size]
    return raw.view(getattr(torch, dtype.name)).view(tuple(array.shape))


def _copy_tile(destination, source):
    if isinstance(destination, np.ndarray):
        np.copyto(destination, source, casting="unsafe")
    else:
        destination.copy_(source)


def _store_tile(output, calculated):
    if output is calculated:
        return
    output_kind = _array_dtype(output).kind
    if _array_dtype(calculated).kind == "c" and output_kind != "c":
        calculated = calculated.real
    if _array_dtype(calculated).kind == "f" and output_kind in "iu":
        bounds = np.iinfo(_array_dtype(output))
        low, high = calculated.min().item(), calculated.max().item()
        if not (isfinite(low) and isfinite(high)
                and int(low) >= bounds.min and int(high) <= bounds.max):
            raise ValueError("floating result cannot be represented by the integer output dtype")
    _copy_tile(output, calculated)


def _integral_scalar(value):
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and isfinite(value) and value == np.trunc(value):
        return int(value)
    return None


def _affine_scalar(value, dtype):
    if dtype.kind in "iu":
        bounds = np.iinfo(dtype)
        value = (_integral_scalar(value) - bounds.min) % (bounds.max - bounds.min + 1) + bounds.min
    return dtype.type(value).item()


class AffineOperation:
    """Evaluate an affine tile in a common dtype, then cast into the output."""

    workspace_bytes = 0

    def __init__(self, scale: float = 1.0, bias: float = 0.0):
        self.scale = scale
        self.bias = bias

    def _compute_dtype(self, source_dtype, output_dtype):
        dtype = _map_dtype(source_dtype, output_dtype)
        if np.iscomplexobj(self.scale) or np.iscomplexobj(self.bias):
            return _map_dtype(dtype, np.dtype("complex64"))
        if dtype.kind in "biu":
            if _integral_scalar(self.scale) is None or _integral_scalar(self.bias) is None:
                return np.dtype("float64")
            if dtype.kind == "b":
                return np.dtype("int64")
        return dtype

    def _map_workspace_bytes(self, descriptors, output_descriptor, *, cuda_alignment):
        dtype = self._compute_dtype(descriptors[0].dtype, output_descriptor.dtype)
        return _typed_workspace_bytes(output_descriptor, dtype, cuda_alignment)

    def process_tile(self, inputs, output, workspace, tile, stream):
        if len(inputs) != 1:
            raise ValueError("AffineOperation requires exactly one input")
        source = inputs[0]
        dtype = self._compute_dtype(_array_dtype(source), _array_dtype(output))
        target = _typed_tile(output, workspace, dtype)
        _copy_tile(target, source)
        scale, bias = _affine_scalar(self.scale, dtype), _affine_scalar(self.bias, dtype)
        if isinstance(target, np.ndarray):
            np.multiply(target, scale, out=target, dtype=dtype)
            np.add(target, bias, out=target, dtype=dtype)
        else:
            target.mul_(scale)
            target.add_(bias)
        _store_tile(output, target)


class AddOperation:
    """Add two aligned inputs in a common dtype, then cast into the output."""

    workspace_bytes = 0

    def _map_workspace_bytes(self, descriptors, output_descriptor, *, cuda_alignment):
        dtype = _map_dtype(*(item.dtype for item in descriptors), output_descriptor.dtype)
        return _typed_workspace_bytes(output_descriptor, dtype, cuda_alignment)

    def process_tile(self, inputs, output, workspace, tile, stream):
        if len(inputs) != 2:
            raise ValueError("AddOperation requires exactly two inputs")
        left, right = inputs
        dtype = _map_dtype(_array_dtype(left), _array_dtype(right), _array_dtype(output))
        target = _typed_tile(output, workspace, dtype)
        _copy_tile(target, left)
        if isinstance(target, np.ndarray):
            np.add(target, right, out=target, dtype=dtype)
        else:
            target.add_(right)
        _store_tile(output, target)


class StencilOperation:
    """3x3 mean filter with a one-pixel halo.

    Pixels outside the matrix are treated as the constant 0 value, so the
    border uses a truncated window. Only rank-2 float/complex matrices are
    supported and every execution Tile must be at least 3x3.
    """

    workspace_bytes = 0
    name = "stencil-mean-3x3"

    def __init__(self, *, constant: float = 0.0):
        self.constant = float(constant)

    def dependency_mode(self) -> str:
        return "snapshot-input"

    def dependencies(self, tile: TileAccess):
        shape = tile.region.shape
        if len(shape) != 2:
            raise StreamingPlanError("StencilOperation supports rank-2 matrices only")
        if min(shape) < 3:
            raise StreamingPlanError("StencilOperation requires Tiles of at least 3x3")
        return (
            HaloRegion(
                (tile.region.starts[0] - 1, tile.region.starts[1] - 1),
                (tile.region.stops[0] + 1, tile.region.stops[1] + 1),
            ),
        )

    def process_tile_with_dependencies(
        self, inputs, output, workspace, tile, stream, dependencies
    ):
        items = dependencies[0]
        if len(items) != 1:
            raise ValueError("StencilOperation requires exactly one input")
        item = items[0]
        requested = item.requested_region
        window = np.full(
            requested.shape, self.constant, dtype=np.float64
        )
        content = item.content_region
        if item.values is not None and not content.is_empty:
            offsets = tuple(
                start - origin
                for start, origin in zip(content.starts, requested.starts)
            )
            slices = tuple(
                slice(offset, offset + length)
                for offset, length in zip(offsets, content.shape)
            )
            window[slices] = item.values
        height, width = tile.region.shape
        accumulator = np.zeros((height, width), dtype=np.float64)
        for dy in range(3):
            for dx in range(3):
                accumulator += window[dy:dy + height, dx:dx + width]
        accumulator /= 9.0
        if isinstance(output, np.ndarray):
            _store_tile(output, accumulator)
        else:
            import torch

            _store_tile(
                output,
                torch.from_numpy(accumulator).to(device=output.device),
            )


def _sum_dtype(dtype):
    if dtype.kind in "biu":
        return np.dtype("int64")
    return np.dtype("complex128" if dtype.kind == "c" else "float64")


def _integer_sum_fits_int64(page):
    size = prod(page.shape)
    bounds = np.iinfo(np.int64)
    low, high = int(page.min().item()), int(page.max().item())
    return low * size >= bounds.min and high * size <= bounds.max


class SumReducer:
    """Exact integer sum, or float64/complex128 accumulation in Page order."""

    workspace_bytes = 0
    name = "sum"

    def initial(self):
        return 0

    def _reduce_workspace_bytes(self, descriptor, *, cuda_alignment):
        dtype = _sum_dtype(np.dtype(descriptor.dtype))
        if cuda_alignment is None:
            return 0
        return _typed_workspace_bytes(descriptor, dtype, cuda_alignment)

    def consume_tile(self, page, workspace, tile: TileAccess, stream):
        dtype = _array_dtype(page)
        on_host = isinstance(page, np.ndarray)
        if dtype.kind in "biu" and not _integer_sum_fits_int64(page):
            host = page if on_host else page.cpu().numpy()
            return sum(map(int, host.flat))
        sum_dtype = _sum_dtype(dtype)
        if on_host:
            return page.sum(dtype=sum_dtype).item()
        target = _typed_tile(page, workspace, sum_dtype)
        if target is not page:
            _copy_tile(target, page)
        return target.sum().item()

    def combine(self, accumulator, partial):
        return accumulator + partial

    def finalize(self, accumulator):
        return accumulator


def _validate_host_partial(partial, page, workspace):
    # Plain containers are checked recursively so a borrowed view cannot be
    # retained indirectly in an otherwise valid partial result.
    pending = [partial]
    seen_containers = set()
    borrowed = tuple(item for item in (page, workspace) if isinstance(item, np.ndarray))
    while pending:
        value = pending.pop()
        value_type = type(value)
        if value_type in (tuple, list, dict):
            if id(value) not in seen_containers:
                seen_containers.add(id(value))
                pending.extend(value)
                if value_type is dict:
                    pending.extend(value.values())
            continue
        if value_type in (type(None), bool, int, float, complex, str, bytes):
            continue
        if isinstance(value, np.generic) and value.dtype.kind in "biufcSU":
            continue
        if value_type.__module__.startswith("torch"):
            if value.device.type != "cpu" or value.requires_grad:
                raise TypeError("reducer partial must contain detached host values")
            value = value.numpy()
        if type(value) is not np.ndarray or value.dtype.hasobject:
            raise TypeError("reducer partial must contain host scalars, plain containers, or host arrays")
        if any(np.may_share_memory(value, buffer) for buffer in borrowed):
            raise TypeError("reducer partial must not borrow the input Page or workspace")
