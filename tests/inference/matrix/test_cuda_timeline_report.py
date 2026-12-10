"""Tests for Nsight Systems SQLite timeline analysis."""

import json
import sqlite3

import pytest

from tools.experiments.cuda_timeline_report import analyze_nsys_sqlite


def _make_nsys_database(path):
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES (1, 'matrix_update_kernel');
            INSERT INTO StringIds VALUES (2, 'cudaLaunchKernel');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, end INTEGER, deviceId INTEGER,
                contextId INTEGER, streamId INTEGER,
                correlationId INTEGER, nameId INTEGER
            );
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (100, 200, 0, 0, 7, 10, 1),
                (150, 250, 0, 0, 7, 11, 1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
                start INTEGER, end INTEGER, deviceId INTEGER,
                contextId INTEGER, streamId INTEGER,
                correlationId INTEGER, bytes INTEGER, copyKind INTEGER
            );
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (240, 300, 0, 0, 7, 12, 1024, 1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
                start INTEGER, end INTEGER, correlationId INTEGER, nameId INTEGER
            );
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (90, 110, 10, 2);
            CREATE TABLE NVTX_EVENTS (
                start INTEGER, end INTEGER, text TEXT
            );
            INSERT INTO NVTX_EVENTS VALUES
                (80, 310, 'u53:seq=0:op=write_page');
            """
        )


def test_analyze_nsys_sqlite_separates_kernel_memcpy_and_api_time(tmp_path):
    database = tmp_path / "trace.sqlite"
    _make_nsys_database(database)
    replay_report = tmp_path / "runtime_replay_report.json"
    replay_report.write_text(
        json.dumps({
            "trace_sha256": "abc123",
            "operation_count": 1,
            "device": "cuda",
            "latency_breakdown_ns": {"general_runtime_event": {"count": 1}},
        }),
        encoding="utf-8",
    )

    report = analyze_nsys_sqlite(
        database,
        replay_report_path=replay_report,
    )

    assert report["kernel_activity"]["count"] == 2
    assert report["kernel_activity"]["total_duration_ns"] == 200
    assert report["kernel_activity"]["busy_union_ns"] == 150
    assert report["kernel_activity"]["top_kernels"][0]["name"] == "matrix_update_kernel"
    assert report["memcpy_activity"]["count"] == 1
    assert report["memcpy_activity"]["total_bytes"] == 1024
    assert report["gpu_activity"]["busy_union_ns"] == 200
    assert report["gpu_activity"]["per_device"]["0"]["busy_union_ns"] == 200
    assert report["gpu_activity"]["overlap_factor"] == pytest.approx(1.3)
    assert report["cuda_api_activity"]["CUPTI_ACTIVITY_KIND_RUNTIME"][
        "total_duration_ns"
    ] == 20
    assert report["nvtx_ranges"]["count"] == 1
    assert report["nvtx_ranges"]["u53_ranges"][0]["label"] == "u53:seq=0:op=write_page"
    attribution = report["nvtx_ranges"]["u53_activity_attribution"][0]
    assert attribution["kernel_count"] == 2
    assert attribution["kernel_overlap_sum_ns"] == 200
    assert attribution["memcpy_count"] == 1
    assert attribution["memcpy_bytes"] == 1024
    assert report["replay_context"]["trace_sha256"] == "abc123"


def test_analyze_nsys_sqlite_rejects_database_without_cuda_activity(tmp_path):
    database = tmp_path / "empty.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
    with pytest.raises(ValueError, match="No CUDA kernel or memcpy activity"):
        analyze_nsys_sqlite(database)
