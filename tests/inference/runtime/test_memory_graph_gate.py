"""Backbone replay alone is insufficient evidence of captured memory execution."""

import unittest

from tests.inference.runtime.test_mixed_workload import evidence
from tools.mixed_workload import compare_memory_graph


def pair():
    reference, candidate = evidence(True), evidence(True)
    for run, enabled in [(reference, False), (candidate, True)]:
        for cell in run["cells"]:
            cell["profile"]["allocation"] = dict(
                memory_graph=dict(
                    enabled=enabled,
                    prepared_layers=[3, 7, 11, 15, 19, 23] if enabled else [],
                    host_metadata_buffer_limit=2,
                    host_metadata_buffers=int(enabled),
                    host_metadata_bytes=1568 * enabled,
                )
            )
            cell["profile"]["memory_progress"] = dict(
                actual_replays=int(enabled),
                preparations=int(enabled),
                eager_decode_layers=0 if enabled else 6,
            )
            for row in cell["correctness"]:
                row["memory_progress"] = dict(
                    actual_replays=int(enabled and row["operation"] == "query")
                )
    return reference, candidate


class MemoryGraphGateTests(unittest.TestCase):
    def test_completed_capture_passes_without_performance_claim(self):
        result = compare_memory_graph(*pair())
        self.assertTrue(result["memory_capture_all_layers"])
        self.assertFalse(result["timing_acceptance"])

    def test_backbone_only_cannot_claim_memory_capture(self):
        left, right = pair()
        right["cells"][0]["profile"]["allocation"]["memory_graph"]["enabled"] = False
        with self.assertRaisesRegex(ValueError, "six memory layers"):
            compare_memory_graph(left, right)

    def test_missing_memory_layer_is_rejected(self):
        left, right = pair()
        right["cells"][0]["profile"]["allocation"]["memory_graph"][
            "prepared_layers"
        ].pop()
        with self.assertRaises(ValueError):
            compare_memory_graph(left, right)

    def test_eager_decode_fallback_cannot_pass_as_full_capture(self):
        left, right = pair()
        right["cells"][0]["profile"]["memory_progress"]["eager_decode_layers"] = 6
        with self.assertRaisesRegex(ValueError, "eager layers"):
            compare_memory_graph(left, right)

    def test_preparations_without_successful_replay_are_rejected(self):
        left, right = pair()
        right["cells"][0]["profile"]["memory_progress"]["actual_replays"] = 0
        with self.assertRaisesRegex(ValueError, "replays disagree"):
            compare_memory_graph(left, right)

    def test_unbounded_metadata_is_rejected(self):
        left, right = pair()
        right["cells"][0]["profile"]["allocation"]["memory_graph"][
            "host_metadata_buffers"
        ] = 3
        with self.assertRaisesRegex(ValueError, "fixed bound"):
            compare_memory_graph(left, right)

    def test_write_cannot_replay_memory_nodes(self):
        left, right = pair()
        right["cells"][0]["correctness"][0]["memory_progress"]["actual_replays"] = 1
        with self.assertRaisesRegex(ValueError, "write reached"):
            compare_memory_graph(left, right)
