"""A mixed serving report cannot pass with missing work or fake Graph evidence."""

import copy
import unittest

from tools.mixed_workload import (
    MIXES,
    compare,
    host_call_delta,
    replay_delta,
    schedule,
    user_streams,
    waves,
)


def evidence(graph):
    cells = []
    state = {str(i): "hash" for i in range(6)}
    for label in MIXES:
        rows = [
            dict(
                event,
                output_ids=[1, 2] if event["operation"] == "query" else None,
                published_before=state.copy(),
                published_after=state.copy(),
                graph_delta={
                    phase: int(graph and event["operation"] == "query")
                    for phase in ("prefill", "decode")
                },
            )
            for event in schedule(label)
        ]
        cells.append(
            dict(
                label=label,
                correctness=rows,
                timing=[
                    dict(
                        rows=copy.deepcopy(rows),
                        published_after={str(i): state.copy() for i in range(4)},
                    )
                ],
                profile=dict(
                    graph_delta={"prefill": int(graph), "decode": int(graph)},
                    cuda_graph_launches=int(graph),
                    output_ids=[r["output_ids"] for r in rows[: sum(MIXES[label])]],
                ),
            )
        )
    return dict(completed=True, source_unchanged=True, cells=cells)


class MixedWorkloadTests(unittest.TestCase):
    def test_schedules_keep_declared_ratios_and_all_four_users(self):
        for label, expected_writes in [
            ("read_mostly", 2),
            ("balanced", 10),
            ("write_mostly", 15),
        ]:
            events = schedule(label)
            self.assertEqual(
                sum(e["operation"] == "commit" for e in events), expected_writes
            )
            self.assertEqual({e["session"] for e in events}, set(range(4)))

    def test_waves_preserve_order_exclusive_sessions_and_commit_admission(self):
        for label in MIXES:
            events = schedule(label)
            result = list(waves(events, 4))
            self.assertEqual([e for wave in result for e in wave], events)
            for wave in result:
                self.assertLessEqual(len(wave), 4)
                self.assertEqual(len({e["session"] for e in wave}), len(wave))
                self.assertLessEqual(sum(e["operation"] == "commit" for e in wave), 2)

    def test_complete_evidence_passes_without_claiming_timing_acceptance(self):
        result = compare(evidence(False), evidence(True))
        self.assertTrue(result["query_tokens_exact"])
        self.assertFalse(result["timing_acceptance"])

    def test_missing_operation_and_source_mutation_fail(self):
        for failure in ("missing", "source"):
            right = evidence(True)
            if failure == "missing":
                right["cells"][0]["correctness"].pop()
            else:
                right["source_unchanged"] = False
            with self.assertRaises(ValueError):
                compare(evidence(False), right)

    def test_capture_or_admission_without_native_launch_cannot_pass(self):
        right = evidence(True)
        right["cells"][0]["profile"]["cuda_graph_launches"] = 0
        with self.assertRaisesRegex(ValueError, "native CUDA Graph"):
            compare(evidence(False), right)

    def test_query_mutation_and_write_replay_are_rejected(self):
        for failure in ("query", "write"):
            right = evidence(True)
            if failure == "query":
                right["cells"][0]["correctness"][1]["published_after"]["0"] = "changed"
            else:
                right["cells"][0]["correctness"][0]["graph_delta"]["decode"] = 1
            with self.assertRaises(ValueError):
                compare(evidence(False), right)

    def test_token_and_final_state_mismatch_are_rejected(self):
        for failure in ("token", "state"):
            right = evidence(True)
            if failure == "token":
                right["cells"][0]["timing"][0]["rows"][1]["output_ids"] = [9]
            else:
                right["cells"][0]["timing"][0]["published_after"]["0"]["0"] = "changed"
            with self.assertRaises(ValueError):
                compare(evidence(False), right)

    def test_counter_reset_is_not_replay_progress(self):
        with self.assertRaises(ValueError):
            replay_delta(dict(prefill=2, decode=3), dict(prefill=1, decode=4))

    def test_independent_streams_keep_per_user_order_without_dropping_work(self):
        for label in MIXES:
            events = schedule(label)
            streams = user_streams(events)
            self.assertEqual(len(streams), 4)
            self.assertEqual(
                sorted(
                    [e for stream in streams for e in stream],
                    key=lambda e: e["sequence"],
                ),
                events,
            )
            for stream in streams:
                self.assertEqual(
                    stream, [e for e in events if e["session"] == stream[0]["session"]]
                )

    def test_mixing_client_strategies_cannot_pass_as_a_graph_comparison(self):
        left, right = evidence(False), evidence(True)
        left["execution_strategy"], right["execution_strategy"] = "waves", "independent"
        with self.assertRaisesRegex(ValueError, "strategies"):
            compare(left, right)

    def test_focused_workload_must_be_declared_instead_of_silently_missing_cells(self):
        left, right = evidence(False), evidence(True)
        for run in (left, right):
            run["cells"] = run["cells"][:1]
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            compare(left, right)
        self.assertTrue(
            compare(left, right, workloads=["read_mostly"])["query_tokens_exact"]
        )
        for workloads in ([], ["unknown"], ["read_mostly", "read_mostly"]):
            with self.assertRaisesRegex(ValueError, "Invalid declared"):
                compare(left, right, workloads=workloads)

    def test_host_wall_deltas_cannot_hide_reset_counters(self):
        before = dict(host_call_wall_us={"begin": dict(calls=2, wall_us=10.0)})
        after = dict(host_call_wall_us={"begin": dict(calls=3, wall_us=12.0)})
        self.assertEqual(
            host_call_delta(before, after)["begin"], dict(calls=1, wall_us=2.0)
        )
        with self.assertRaisesRegex(ValueError, "went backwards"):
            host_call_delta(after, before)
