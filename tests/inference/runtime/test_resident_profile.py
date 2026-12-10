"""Trace accounting distinguishes nested CPU scopes and overlapping GPU work."""

import unittest

from tools.resident_profile import summarize, union_us


def event(name, category, start, duration, *, external=None, pid=1, tid=1):
    return dict(
        name=name,
        cat=category,
        ts=start,
        dur=duration,
        ph="X",
        pid=pid,
        tid=tid,
        args={} if external is None else {"External id": external},
    )


class ResidentProfileTests(unittest.TestCase):
    def test_overlapping_operations_are_not_wall_time(self):
        events = [
            event("memt.profile.layer", "user_annotation", 0, 100),
            event("memt.profile.compute.state_read", "user_annotation", 10, 20),
            event("aten::read", "cpu_op", 12, 3, external=8),
            event("aten::backbone", "cpu_op", 110, 3, external=9),
            event("read_kernel", "kernel", 150, 20, external=8, pid=0),
            event("backbone_kernel", "kernel", 160, 30, external=9, pid=0),
        ]
        result = summarize(events)
        self.assertEqual(result["gpu_work_us"], 50)
        self.assertEqual(result["gpu_busy_union_us"], 40)
        self.assertEqual(result["memory_gpu_work_fraction"], 0.4)
        self.assertEqual(result["gpu_work_by_scope_us"]["compute.state_read"], 20)
        self.assertEqual(result["cpu_scope_union_us"]["layer"], 100)

    def test_missing_external_ids_are_never_claimed_as_memory(self):
        result = summarize([event("unknown", "kernel", 0, 10, pid=0)])
        self.assertEqual(result["attribution_coverage"], 0)
        self.assertEqual(result["memory_gpu_work_fraction"], 0)

    def test_ambiguous_process_external_ids_remain_unattributed(self):
        result = summarize(
            [
                event("a", "cpu_op", 1, 2, external=3, pid=1),
                event("memt.profile.layer", "user_annotation", 0, 20, pid=2),
                event("b", "cpu_op", 1, 2, external=3, pid=2),
                event("kernel", "kernel", 40, 5, external=3, pid=0),
            ]
        )
        self.assertEqual(result["attribution_coverage"], 0)

    def test_empty_trace_has_no_invented_fraction(self):
        self.assertIsNone(summarize([])["memory_gpu_work_fraction"])

    def test_interval_union_handles_containment_and_gaps(self):
        self.assertEqual(union_us([(0, 10), (2, 5), (12, 15)]), 13)

    def test_triton_without_external_id_uses_cuda_launch_correlation(self):
        launch = event("cuLaunchKernel", "cuda_driver", 2, 3)
        launch["args"]["correlation"] = 42
        kernel = event("triton_read", "kernel", 100, 8, pid=0)
        kernel["args"]["correlation"] = 42
        result = summarize(
            [event("memt.profile.compute.state_read", "user_annotation", 0, 10), launch, kernel]
        )
        self.assertEqual(result["attribution_coverage"], 1)
        self.assertEqual(result["gpu_work_by_scope_us"]["compute.state_read"], 8)

    def test_copy_bytes_have_the_launch_owner(self):
        launch = event("cudaMemcpyAsync", "cuda_runtime", 2, 1)
        launch["args"]["correlation"] = 7
        copy = event("Memcpy HtoD", "gpu_memcpy", 100, 2, pid=0)
        copy["args"].update(correlation=7, bytes=64)
        result = summarize(
            [event("memt.profile.management.begin", "user_annotation", 0, 10), launch, copy]
        )
        self.assertEqual(result["transfers"]["management.begin:Memcpy HtoD"]["bytes"], 64)

    def test_cpu_wait_is_not_added_to_gpu_work(self):
        result = summarize(
            [
                event("memt.profile.execute", "user_annotation", 0, 100),
                event("cudaStreamSynchronize", "cuda_runtime", 5, 80),
            ]
        )
        self.assertEqual(result["gpu_work_us"], 0)
        call = result["cpu_cuda_calls_by_scope"]["execute"]["cudaStreamSynchronize"]
        self.assertEqual(call, dict(operations=1, cpu_us=80))

    def test_native_replay_scope_is_not_misclassified_as_memory_gpu_work(self):
        launch = event("cudaGraphLaunch", "cuda_runtime", 2, 3)
        launch["args"]["correlation"] = 42
        kernel = event("backbone", "kernel", 100, 8, pid=0)
        kernel["args"]["correlation"] = 42
        result = summarize(
            [
                event("memt.profile.native.decode_replay", "user_annotation", 0, 10),
                launch,
                kernel,
            ]
        )
        self.assertEqual(result["gpu_work_by_scope_us"]["native.decode_replay"], 8)
        self.assertEqual(result["memory_gpu_work_fraction"], 0)
