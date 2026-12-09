"""Synthetic trace validation: no CUDA DLL or device required."""
import json
from pathlib import Path
import tempfile
import unittest

from tests.execution.examples.cuda_overlap_trace import CuptiTrace


class TraceContractTests(unittest.TestCase):
    def make_trace(self, directory):
        trace = CuptiTrace.__new__(CuptiTrace)
        trace._output = Path(directory) / "trace.json"
        trace._errors = []
        trace._windows = [("execution", 0, 100, 4, 8)]
        trace._records = [("h2d", 1, 20, 1, 4), ("kernel", 10, 50, 2, 0),
                          ("d2h", 40, 70, 3, 8)]
        return trace

    def test_asymmetric_and_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = self.make_trace(directory)
            trace._write()
            summary = json.loads(trace._output.read_text())["summary"]["execution"]
            self.assertEqual(summary["bytes"], {"h2d": 4, "d2h": 8})
            self.assertAlmostEqual(summary["device_ms"]["h2d_compute_overlap"], 10 / 1e6)
            self.assertAlmostEqual(summary["device_ms"]["d2h_compute_overlap"], 10 / 1e6)
            self.assertEqual(summary["device_ms"]["all_three_overlap"], 0)

    def test_invalid_trace_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = self.make_trace(directory)
            trace._windows = [("execution", 0, 100, 8, 8)]
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                trace._write()
            trace = self.make_trace(directory)
            trace._records.append(("kernel", 90, 110, 2, 0))
            with self.assertRaisesRegex(RuntimeError, "crosses"):
                trace._write()
            trace = self.make_trace(directory)
            trace._errors = ["CUPTI dropped 1 records"]
            with self.assertRaisesRegex(RuntimeError, "dropped"):
                trace._write()
