"""Step lifecycle spans: recorded when a tracer is supplied, no-ops by default."""

import unittest
from contextlib import nullcontext

import torch

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.tracing import RuntimeTracer, default_tracer
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_fixtures import execution_pool as pool

LAYERS = (2, 5)


class RecordingTracer:
    def __init__(self):
        self.spans = []

    def start_as_current_span(self, name, attributes=None):
        self.spans.append((name, dict(attributes or {})))
        return nullcontext()


class TracingTests(unittest.TestCase):
    def setUp(self):
        self.recorded = RecordingTracer()
        self.pool = pool()
        self.runtime = MemoryRuntime(self.pool, tracer=RuntimeTracer(self.recorded))
        self.sessions = self.runtime.worker_sessions
        self.sessions.create("a")

    def forward(self, rid, transaction=None):
        self.sessions.prepare(rid, transaction)
        self.runtime.begin(batch([rid]))
        for layer in LAYERS:
            output = torch.empty(1, 2)
            self.runtime.run_layer(layer, torch.ones(1, 2), output, Compute())
        self.runtime.finish(True)
        self.sessions.fence("a")

    def test_query_and_commit_steps_emit_spans(self):
        self.forward("memt|a|query|q")
        self.sessions.begin("a", "t")
        self.forward("memt|a|commit:1|c", transaction="t")
        self.sessions.fence("a")
        self.sessions.publish("a", "t")
        names = [name for name, _ in self.recorded.spans]
        for expected in (
            "memt.step.begin",
            "memt.admission",
            "memt.step.layer",
            "memt.step.finish",
            "memt.publish",
        ):
            self.assertIn(expected, names)
        layers = [
            attributes["layer"]
            for name, attributes in self.recorded.spans
            if name == "memt.step.layer"
        ]
        self.assertEqual(layers, list(LAYERS) * 2)
        begins = [
            attributes
            for name, attributes in self.recorded.spans
            if name == "memt.step.begin"
        ]
        self.assertEqual([value["rids"] for value in begins], [1, 1])
        self.assertEqual([value["graph"] for value in begins], [False, False])

    def test_default_tracer_is_a_noop_without_a_provider(self):
        self.assertIsNotNone(default_tracer())
        with RuntimeTracer().span("memt.noop", session="a") as span:
            # Without a configured provider every span stays non-recording.
            self.assertFalse(span.is_recording())


if __name__ == "__main__":
    unittest.main()
