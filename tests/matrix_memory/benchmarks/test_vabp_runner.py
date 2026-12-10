"""CPU control checks; never interpret these timings as GPU performance."""

import tempfile
import unittest
from pathlib import Path

from benchmarks.vabp.runner import MODES, run_sample
from benchmarks.vabp.schema import save_sample
from benchmarks.vabp.workloads import Workload


class VABPRunnerTests(unittest.TestCase):
    def test_four_modes_and_locality_controls(self):
        for pattern in ("cyclic", "grouped", "unique", "capacity-fit"):
            with self.subTest(pattern=pattern):
                workload = Workload(pattern, page_bytes=4096, tiles=16)
                samples = {mode: run_sample(workload, mode, commit="cpu-control") for mode in MODES}
                counts = {
                    mode: sample["execution_counters"]["upload_count"]
                    for mode, sample in samples.items()
                }
                for sample in samples.values():
                    self.assertTrue(sample["output_verified"])
                    self.assertIsNone(sample["physical_h2d_bytes"])
                if pattern == "cyclic":
                    self.assertLess(counts["vabp-serial"], counts["fifo-serial"])
                    self.assertLess(counts["vabp-pipe2"], counts["fifo-pipe2"])
                else:
                    expected = 16 if pattern == "unique" else 4
                    self.assertEqual(set(counts.values()), {expected})

    def test_append_only_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            save_sample(path, {"status": "ok"})
            with self.assertRaises(FileExistsError):
                save_sample(path, {"status": "failed"})
