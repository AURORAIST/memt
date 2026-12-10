"""CUPTI activity collection for the Windows x64 CUDA Toolkit 12.6."""

import ctypes as c
import json
from contextlib import contextmanager
from pathlib import Path

_MEMCPY = 1
_CONCURRENT_KERNEL = 10
_END_OF_BUFFER = 12
_COPY_KIND = {1: "h2d", 2: "d2h"}


class _Memcpy(c.Structure):
    # Prefix of CUpti_ActivityMemcpy5 from cupti_activity.h.
    _fields_ = [
        ("kind", c.c_int),
        ("copy_kind", c.c_uint8),
        ("source", c.c_uint8),
        ("destination", c.c_uint8),
        ("flags", c.c_uint8),
        ("bytes", c.c_uint64),
        ("start", c.c_uint64),
        ("end", c.c_uint64),
        ("device", c.c_uint32),
        ("context", c.c_uint32),
        ("stream", c.c_uint32),
    ]


class _Kernel(c.Structure):
    # Prefix of CUpti_ActivityKernel9 from cupti_activity.h.
    _fields_ = [
        ("kind", c.c_int),
        ("cache", c.c_uint8),
        ("shared", c.c_uint8),
        ("registers", c.c_uint16),
        ("partition_request", c.c_int),
        ("partition_execution", c.c_int),
        ("start", c.c_uint64),
        ("end", c.c_uint64),
        ("completed", c.c_uint64),
        ("device", c.c_uint32),
        ("context", c.c_uint32),
        ("stream", c.c_uint32),
    ]


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _intersection(left, right):
    a = b = 0
    while a < len(left) and b < len(right):
        start = max(left[a][0], right[b][0])
        end = min(left[a][1], right[b][1])
        if start < end:
            yield start, end
        if left[a][1] < right[b][1]:
            a += 1
        else:
            b += 1


def _duration_ms(intervals):
    return sum(end - start for start, end in intervals) / 1_000_000


class CuptiTrace:
    def __init__(self, dll, output):
        self._lib = c.WinDLL(str(Path(dll).resolve(strict=True)))
        self._output = Path(output)
        self._buffers = {}
        self._records = []
        self._windows = []
        self._errors = []
        request = c.WINFUNCTYPE(
            None, c.POINTER(c.c_void_p), c.POINTER(c.c_size_t), c.POINTER(c.c_size_t)
        )
        complete = c.WINFUNCTYPE(None, c.c_void_p, c.c_uint32, c.c_void_p, c.c_size_t, c.c_size_t)
        self._request = request(self._request_buffer)
        self._complete = complete(self._complete_buffer)
        self._register = self._function("cuptiActivityRegisterCallbacks", request, complete)
        self._next = self._function(
            "cuptiActivityGetNextRecord", c.c_void_p, c.c_size_t, c.POINTER(c.c_void_p)
        )
        self._dropped = self._function(
            "cuptiActivityGetNumDroppedRecords", c.c_void_p, c.c_uint32, c.POINTER(c.c_size_t)
        )
        self._enable = self._function("cuptiActivityEnable", c.c_int)
        self._disable = self._function("cuptiActivityDisable", c.c_int)
        self._flush = self._function("cuptiActivityFlushAll", c.c_uint32)
        self._timestamp = self._function("cuptiGetTimestamp", c.POINTER(c.c_uint64))
        self._error_string = self._function("cuptiGetResultString", c.c_int, c.POINTER(c.c_char_p))

    def _function(self, name, *arguments):
        func = getattr(self._lib, name)
        func.argtypes = arguments
        func.restype = c.c_int
        return func

    def _check(self, status):
        if status:
            detail = c.c_char_p()
            self._error_string(status, c.byref(detail))
            raise RuntimeError(f"CUPTI error {status}: {detail.value!r}")

    def _request_buffer(self, pointer, size, max_records):
        buffer = c.create_string_buffer(1 << 20)
        address = c.addressof(buffer)
        self._buffers[address] = buffer
        pointer[0], size[0], max_records[0] = address, c.sizeof(buffer), 0

    def _complete_buffer(self, context, stream, buffer, size, valid_size):
        try:
            record = c.c_void_p()
            while valid_size:
                status = self._next(buffer, valid_size, c.byref(record))
                if status == _END_OF_BUFFER:
                    break
                self._check(status)
                kind = c.c_int.from_address(record.value).value
                if kind == _MEMCPY:
                    item = _Memcpy.from_address(record.value)
                    category = _COPY_KIND.get(item.copy_kind, "other-copy")
                    bytes_copied = item.bytes
                elif kind == _CONCURRENT_KERNEL:
                    item = _Kernel.from_address(record.value)
                    category, bytes_copied = "kernel", 0
                else:
                    continue
                if item.start and item.end > item.start:
                    self._records.append(
                        (category, item.start, item.end, item.stream, bytes_copied)
                    )
            dropped = c.c_size_t()
            self._check(self._dropped(context, stream, c.byref(dropped)))
            if dropped.value:
                raise RuntimeError(f"CUPTI dropped {dropped.value} records")
        except Exception as exc:
            self._errors.append(str(exc))
        finally:
            self._buffers.pop(buffer, None)

    def __enter__(self):
        self._check(self._register(self._request, self._complete))
        self._check(self._enable(_MEMCPY))
        self._check(self._enable(_CONCURRENT_KERNEL))
        return self

    def _time_ns(self):
        stamp = c.c_uint64()
        self._check(self._timestamp(c.byref(stamp)))
        return stamp.value

    @contextmanager
    def window(
        self, label, expected_bytes=None, *, expected_h2d_bytes=None, expected_d2h_bytes=None
    ):
        if expected_bytes is not None:
            if expected_h2d_bytes is not None or expected_d2h_bytes is not None:
                raise ValueError("use either symmetric or independent byte counts")
            expected_h2d_bytes = expected_d2h_bytes = expected_bytes
        if any(
            type(value) is not int or value < 0
            for value in (expected_h2d_bytes, expected_d2h_bytes)
        ):
            raise ValueError("both transfer byte counts must be non-negative integers")
        start = self._time_ns()
        yield
        self._windows.append(
            (label, start, self._time_ns(), expected_h2d_bytes, expected_d2h_bytes)
        )

    def __exit__(self, exc_type, exc, tb):
        self._check(self._flush(0))
        self._check(self._disable(_CONCURRENT_KERNEL))
        self._check(self._disable(_MEMCPY))
        if exc_type is None:
            self._write()

    def _write(self):
        if self._errors:
            raise RuntimeError("; ".join(self._errors))
        events = []
        summaries = {}
        if not self._windows:
            raise RuntimeError("no CUPTI measurement windows")
        origin = self._windows[0][1]
        for label, start, end, expected_h2d_bytes, expected_d2h_bytes in self._windows:
            groups = {key: [] for key in ("h2d", "kernel", "d2h")}
            totals = {"h2d": 0, "d2h": 0}
            stream_ids = {key: set() for key in groups}
            for kind, begin, finish, stream, size in self._records:
                if finish <= start or begin >= end:
                    continue
                if not (start <= begin < finish <= end):
                    raise RuntimeError(f"GPU activity crosses window boundary in {label}")
                if kind not in groups:
                    continue
                groups[kind].append((begin, finish))
                stream_ids[kind].add(stream)
                if kind in totals:
                    totals[kind] += size
                events.append(
                    {
                        "ph": "X",
                        "pid": label,
                        "tid": stream,
                        "name": kind,
                        "ts": (begin - origin) / 1_000,
                        "dur": (finish - begin) / 1_000,
                        "args": {"bytes": size},
                    }
                )
            if (
                totals != {"h2d": expected_h2d_bytes, "d2h": expected_d2h_bytes}
                or not groups["kernel"]
            ):
                raise RuntimeError(
                    f"Incomplete GPU trace in {label}: {totals}, kernels={len(groups['kernel'])}"
                )
            h2d, kernels, d2h = (_union(groups[key]) for key in ("h2d", "kernel", "d2h"))
            h2d_compute = list(_intersection(h2d, kernels))
            summaries[label] = {
                "counts": {kind: len(records) for kind, records in groups.items()},
                "streams": {kind: sorted(ids) for kind, ids in stream_ids.items()},
                "device_ms": {
                    "h2d": _duration_ms(h2d),
                    "compute": _duration_ms(kernels),
                    "d2h": _duration_ms(d2h),
                    "h2d_compute_overlap": _duration_ms(h2d_compute),
                    "d2h_compute_overlap": _duration_ms(_intersection(d2h, kernels)),
                    "all_three_overlap": _duration_ms(_intersection(h2d_compute, d2h)),
                },
                "bytes": totals,
            }
        with self._output.open("x", encoding="utf-8") as stream:
            json.dump({"traceEvents": events, "summary": summaries}, stream)
        print("CUPTI DEVICE TIMELINE SUMMARY:", json.dumps(summaries), flush=True)
