"""Runtime.open(resource_ledger=..., ledger_path=...) 关闭时追加落盘。"""

import tempfile
import unittest
from pathlib import Path

from memt_stack.matrix_memory import Runtime
from memt_stack.matrix_memory.observability import ResourceCostLedger


class RuntimeLedgerOutputTests(unittest.TestCase):
    def test_explicit_ledger_path_is_appended_on_close(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            ledger = ResourceCostLedger(run_id="runtime-output")
            with Runtime.open(
                device="cpu", resource_ledger=ledger, ledger_path=path
            ) as runtime:
                runtime.sample_resource_usage()
            self.assertTrue(path.is_file())
            loaded = ResourceCostLedger.read_jsonl(path)
            self.assertEqual(len(loaded), len(ledger))
            self.assertEqual(
                {event.event_type for event in loaded.events()}, {"sample"}
            )

    def test_ledger_path_requires_an_explicit_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            with self.assertRaises(ValueError):
                Runtime.open(device="cpu", ledger_path=path)


if __name__ == "__main__":
    unittest.main()
