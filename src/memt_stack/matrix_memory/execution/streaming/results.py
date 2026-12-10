# 流式执行结果与报告的数据结构。

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class StreamingExecutionReport:
    operation: str
    source_object_ids: tuple[str, ...]
    destination_object_id: Optional[str]
    tile_count: int
    tiles_processed: int
    input_bytes_processed: int
    output_bytes_written: int
    workspace_bytes_per_tile: int
    minimum_pool_bytes: int
    pool_capacity_bytes: int
    peak_pool_allocated_bytes: int
    peak_resident_page_bytes: int
    h2d_bytes: int
    device_evictions: int
    max_host_output_page_bytes: int
    max_staged_page_bytes: int
    elapsed_seconds: float
    commit_generation: Optional[int]
    committed: bool
    backend: str
    overlap_enabled: bool = False
    pipeline_depth: int = 1
    d2h_bytes: int = 0
    pinned_staging_capacity_bytes: int = 0
    pinned_staging_peak_bytes: int = 0
    host_staging_capacity_bytes: int = 0
    host_staging_peak_bytes: int = 0
    cleanup_errors: tuple[str, ...] = ()
    logical_page_shape: tuple[int, ...] = ()
    execution_tile_shape: tuple[int, ...] = ()
    candidate_payload_bytes_written: int = 0
    published_payload_bytes: int = 0
    staging_disk_bytes: int = 0
    commit_seconds: float = 0.0


@dataclass(frozen=True)
class StreamingResult:
    handle: Any
    report: StreamingExecutionReport


@dataclass(frozen=True)
class StreamingReductionResult:
    value: Any
    report: StreamingExecutionReport
