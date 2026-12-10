"""Regression tests for the packaged ``gmmr`` CLI smoke entry point.

The CLI defaults to the CPU reference backend so that a bare ``python -m memt_stack.matrix_memory``
stays fast on machines that have torch installed but are not using a GPU. The
previous default (``device="auto"``) imported torch to probe for CUDA on every
invocation, adding several seconds even for a 6x4 conformance smoke run.
"""

import sys
import unittest
from subprocess import run


class CliSmokeTests(unittest.TestCase):
    def test_help_advertises_cpu_default(self):
        completed = run(
            [sys.executable, "-m", "memt_stack.matrix_memory", "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("cpu (default)", completed.stdout)

    def test_default_smoke_runs_without_importing_torch(self):
        code = (
            "import sys\n"
            "from memt_stack.matrix_memory.__main__ import main\n"
            "rc = main()\n"
            "print('TORCH_IMPORTED', 'torch' in sys.modules)\n"
            "sys.exit(rc)\n"
        )
        completed = run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("STANDALONE RUNTIME A/B/C PASSED", completed.stdout)
        self.assertIn("TORCH_IMPORTED False", completed.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
