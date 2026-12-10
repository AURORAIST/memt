import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ResourceLedgerSmokeRunnerTests(unittest.TestCase):
    def test_smoke_runner_persists_jsonl_and_summary(self):
        repository_root = Path(__file__).resolve().parents[3]
        inference_dir = repository_root / "memt" / "inference"
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.experiments.resource_ledger_smoke",
                    "--output-dir",
                    str(output_dir),
                    "--device",
                    "cpu",
                    "--pool-bytes",
                    "512",
                ],
                cwd=inference_dir,
                check=True,
                capture_output=True,
                text=True,
            )
            events_path = output_dir / "resource_events.jsonl"
            summary_path = output_dir / "resource_summary.json"
            self.assertTrue(events_path.is_file())
            self.assertTrue(summary_path.is_file())
            events = [
                json.loads(line)
                for line in events_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            saved_report = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(saved_report["passed"])
            self.assertEqual(len(events), saved_report["event_count"])
            self.assertEqual(saved_report["summary"]["live_allocation_count"], 0)


if __name__ == "__main__":
    unittest.main()
