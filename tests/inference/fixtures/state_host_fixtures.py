"""Small real pinned pools and opt-in mandatory CUDA hardware checks."""

import os
import unittest

import torch

from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig

SHAPES = {2: (1, 2, 3, 5), 7: (1, 1, 2, 7)}


def host_pool(capacity=3, shapes=None):
    shapes = SHAPES if shapes is None else shapes
    return HostStatePool(
        shapes,
        config=HostPoolConfig(capacity, capacity * state_bytes_per_session(shapes)),
    )


class PinnedHardwareTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            test = torch.empty(1, pin_memory=True)
            if not test.is_pinned() or not torch.cuda.is_available():
                raise RuntimeError("Real pinned allocation and CUDA device required")
        except RuntimeError as error:
            if os.environ.get("MEMT_TEST_REQUIRE_CUDA") == "1":
                raise
            raise unittest.SkipTest(str(error)) from error
