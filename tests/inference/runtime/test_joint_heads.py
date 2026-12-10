"""Bounded selection tests independent of model projections."""
from memt_stack.inference.models.common.joint_heads import execute_ready_heads
from memt_stack.inference.runtime.metrics import RuntimeMetrics


def test_joint_head_selection_reobserves_cost_and_executes_every_head_once():
    trace = []
    costs = [[8, 0, 8], [4, 4, 0]]

    class Sample:
        ids = (0, 1, 2)

        def __init__(self, sample):
            self.sample = sample

        def cost(self, head):
            return costs[self.sample][head]

        def run(self, head):
            trace.append((self.sample, head))
            # First completion changes actual cost of a different candidate.
            if len(trace) == 1:
                costs[1][0] = 0

    metrics = RuntimeMetrics()
    execute_ready_heads([Sample(0), Sample(1)], ready_window=2, metrics=metrics)
    assert trace[:2] == [(0, 1), (1, 0)]
    assert sorted(trace) == [(s, h) for s in range(2) for h in range(3)]
    counters = metrics.counters()
    assert counters["memt_u4_head_executions_total"] == 6
    assert counters["memt_u4_head_joint_choices_total"] > 0


def test_joint_pipeline_groups_only_same_writer_and_completes_all_heads():
    trace = []

    class Sample:
        ids = (0, 1, 2)
        writer = object()

        def __init__(self, sample):
            self.sample = sample

        def cost(self, head):
            return 0

        def run(self, head):
            trace.append((self.sample, (head,)))

        def run_many(self, heads):
            trace.append((self.sample, tuple(heads)))
            return 2

    metrics = RuntimeMetrics()
    execute_ready_heads([Sample(0), Sample(1)], ready_window=2,
                        metrics=metrics, pipeline_depth=2)
    assert trace[:2] == [(0, (0, 1)), (1, (0, 1))]
    assert sorted((s, h) for s, hs in trace for h in hs) == [
        (s, h) for s in range(2) for h in range(3)]
    assert metrics.counters()["memt_u4_joint_pipeline_groups_total"] == 2
