import json
import tempfile
import unittest
from pathlib import Path

from memt.inference.tools.experiments.resource_ledger_smoke import run_smoke


class ResourceLedgerSmokeRunnerTests(unittest.TestCase):
    def test_smoke_runner_persists_jsonl_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_smoke(Path(directory), device="cpu", pool_bytes=512)
            events_path = Path(report["events_path"])
            summary_path = Path(report["summary_path"])
            self.assertTrue(report["passed"])
            self.assertTrue(events_path.is_file())
            self.assertTrue(summary_path.is_file())
            events = [
                json.loads(line)
                for line in events_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            saved_report = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(len(events), report["event_count"])
            self.assertEqual(saved_report["run_id"], report["run_id"])
            self.assertEqual(saved_report["summary"]["live_allocation_count"], 0)


if __name__ == "__main__":
    unittest.main()
