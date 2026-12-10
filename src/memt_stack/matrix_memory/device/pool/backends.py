# DevicePool 后端：确定性字节数组后端与 CUDA 张量后端。

from __future__ import annotations

import ctypes
from math import prod

import numpy as np

from ..device_events import CompletedDeviceEvent, TorchCudaEvent


class BytearrayDeviceBackend:
    """Deterministic byte-addressable backend for allocator tests.

    This is not GPU memory. It exercises exactly the same offset allocator and
    buffer lifetime rules without requiring CUDA hardware.
    """

    name = "bytearray-test"
    device = "cpu-test"

    def allocate_pool(self, capacity_bytes: int, alignment: int):
        base_alignment = max(256, alignment)
        return bytearray(capacity_bytes + base_alignment - 1)

    def aligned_base_offset(self, storage, alignment: int) -> int:
        base_alignment = max(256, alignment)
        address = ctypes.addressof(ctypes.c_char.from_buffer(storage))
        return (-address) % base_alignment

    def free_pool(self, storage) -> None:
        # The DevicePool drops its only strong reference after this call.
        return None

    def record_event(self, stream=None):
        # All bytearray operations are synchronous and complete on return.
        return CompletedDeviceEvent()

    def synchronize_device(self) -> None:
        return None

    def write(self, storage, offset: int, payload: bytes) -> None:
        storage[offset:offset + len(payload)] = payload

    def copy_from_host_async(self, storage, offset: int, host_buffer, length: int, stream=None):
        raw = bytes(host_buffer[:length])
        storage[offset:offset + length] = raw
        return CompletedDeviceEvent()

    def copy_to_host_async(self, storage, offset: int, host_buffer, length: int, stream=None):
        host_buffer[:length] = storage[offset:offset + length]
        return CompletedDeviceEvent()

    def read(self, storage, offset: int, length: int) -> bytes:
        return bytes(storage[offset:offset + length])

    def view(self, storage, offset: int, dtype: str, shape):
        # NumPy has no built-in bfloat16 dtype. For allocator tests, expose its
        # 16-bit storage representation as uint16; the CUDA backend returns the
        # native torch.bfloat16 view.
        np_dtype = np.dtype("uint16") if dtype == "bfloat16" else np.dtype(dtype)
        return np.ndarray(
            shape=tuple(shape),
            dtype=np_dtype,
            buffer=storage,
            offset=offset,
        )


class TorchCudaBackend:
    """One contiguous CUDA uint8 tensor used as the DevicePool backing region.

    PyTorch is imported lazily. The pool is allocated once; DeviceBuffer
    allocations are slices of this tensor and do not call cudaMalloc again.
    """

    name = "torch-cuda"

    def __init__(self, device: str = "cuda:0"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "TorchCudaBackend requires PyTorch; install a CUDA-enabled "
                "PyTorch build or pass BytearrayDeviceBackend for tests"
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("TorchCudaBackend requires an available CUDA device")

        self._torch = torch
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError("TorchCudaBackend device must be a CUDA device")
        if self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        if self._device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {self._device.index} is unavailable")
        self.device = str(self._device)

    def allocate_pool(self, capacity_bytes: int, alignment: int):
        base_alignment = max(256, alignment)
        return self._torch.empty(
            capacity_bytes + base_alignment - 1,
            dtype=self._torch.uint8,
            device=self._device,
        )

    def aligned_base_offset(self, storage, alignment: int) -> int:
        # CUDA allocator base alignment is not assumed. Reserve padding and
        # align the logical pool start to at least 256 bytes (or the requested
        # pool alignment if larger).
        base_alignment = max(256, alignment)
        return (-int(storage.data_ptr())) % base_alignment

    def free_pool(self, storage) -> None:
        # DevicePool only calls this after all tracked leases/events have
        # completed. Avoid a device-wide synchronization on the normal path.
        return None

    def record_event(self, stream=None):
        if stream is None:
            stream = self._torch.cuda.current_stream(device=self._device)
        stream_device = getattr(stream, "device", self._device)
        if self._torch.device(stream_device) != self._device:
            raise ValueError(
                f"stream device {stream_device} does not match pool device {self._device}"
            )
        event = self._torch.cuda.Event(enable_timing=False, blocking=False)
        event.record(stream)
        return TorchCudaEvent(event, self._torch, self._device)

    def synchronize_device(self) -> None:
        self._torch.cuda.synchronize(self._device)

    def write(self, storage, offset: int, payload: bytes) -> None:
        host = np.frombuffer(payload, dtype=np.uint8).copy()
        host_tensor = self._torch.from_numpy(host)
        storage.narrow(0, offset, len(payload)).copy_(host_tensor, non_blocking=False)

    def _validate_pinned_host(self, host_tensor, length: int):
        if not isinstance(host_tensor, self._torch.Tensor):
            raise TypeError("CUDA asynchronous transfers require a torch.Tensor staging buffer")
        if host_tensor.device.type != "cpu" or not host_tensor.is_pinned():
            raise ValueError("CUDA asynchronous transfers require pinned CPU memory")
        if host_tensor.dtype != self._torch.uint8 or not host_tensor.is_contiguous():
            raise TypeError("pinned staging tensor must be contiguous torch.uint8")
        if host_tensor.numel() < length:
            raise ValueError("pinned staging tensor is smaller than the requested transfer")

    def copy_from_host_async(self, storage, offset: int, host_tensor, length: int, stream=None):
        self._validate_pinned_host(host_tensor, length)
        if stream is None:
            stream = self._torch.cuda.current_stream(device=self._device)
        if self._torch.device(getattr(stream, "device", self._device)) != self._device:
            raise ValueError("copy stream device does not match DevicePool device")
        with self._torch.cuda.stream(stream):
            storage.narrow(0, offset, length).copy_(
                host_tensor.narrow(0, 0, length), non_blocking=True
            )
            return self.record_event(stream)

    def copy_to_host_async(self, storage, offset: int, host_tensor, length: int, stream=None):
        self._validate_pinned_host(host_tensor, length)
        if stream is None:
            stream = self._torch.cuda.current_stream(device=self._device)
        if self._torch.device(getattr(stream, "device", self._device)) != self._device:
            raise ValueError("copy stream device does not match DevicePool device")
        with self._torch.cuda.stream(stream):
            host_tensor.narrow(0, 0, length).copy_(
                storage.narrow(0, offset, length), non_blocking=True
            )
            return self.record_event(stream)

    def read(self, storage, offset: int, length: int) -> bytes:
        host = storage.narrow(0, offset, length).to(device="cpu")
        return host.numpy().tobytes()

    def view(self, storage, offset: int, dtype: str, shape):
        if dtype == "bfloat16":
            dtype_name, itemsize = "bfloat16", 2
        else:
            np_dtype = np.dtype(dtype)
            dtype_name, itemsize = np_dtype.name, np_dtype.itemsize
        torch_dtype = {
            "bool": self._torch.bool,
            "int8": self._torch.int8,
            "uint8": self._torch.uint8,
            "int16": self._torch.int16,
            "int32": self._torch.int32,
            "int64": self._torch.int64,
            "float16": self._torch.float16,
            "bfloat16": self._torch.bfloat16,
            "float32": self._torch.float32,
            "float64": self._torch.float64,
            "complex64": self._torch.complex64,
            "complex128": self._torch.complex128,
        }.get(dtype_name)
        if torch_dtype is None:
            raise TypeError(f"unsupported Torch CUDA view dtype: {dtype_name}")
        byte_length = int(prod(shape)) * itemsize
        return (
            storage.narrow(0, offset, byte_length)
            .view(torch_dtype)
            .view(tuple(shape))
        )
