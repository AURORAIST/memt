"""Fused WY-U scan: bit-identical commit results with one kernel fewer."""

import os
import unittest
from unittest.mock import patch

import torch

from memt_stack.inference.models.qwen.ops.packed import token_memory_packed
from tests.inference.fixtures.state_host_fixtures import PinnedHardwareTestCase

LENGTHS = (130, 7)
SHAPE = (1, sum(LENGTHS), 2, 64)
OPTIONS = dict(lengths=LENGTHS, scale=64**-0.5, chunk_tokens=64)


class FusedWyTests(PinnedHardwareTestCase):
    def inputs(self):
        torch.manual_seed(7)
        make = lambda: torch.randn(SHAPE, dtype=torch.bfloat16, device="cuda") * 0.2  # noqa: E731
        q, k, v, write = [make() for _ in range(4)]
        return (
            q,
            k,
            v,
            write,
            torch.ones(SHAPE, dtype=torch.bfloat16, device="cuda"),
            -torch.rand(SHAPE, dtype=torch.float32, device="cuda"),
            (torch.randn(2, 2, 64, 64, device="cuda") * 0.1).float(),
        )

    def run_scan(self, fused, inputs):
        q, k, v, write, erase, decay, states = inputs
        with patch.dict(
            os.environ, {"MEMT_EXPERIMENT_FUSED_WY_U": "1" if fused else "0"}
        ):
            read, final = token_memory_packed(
                q,
                k,
                v,
                decay,
                write,
                states.clone(),
                states.clone(),
                erase=erase,
                **OPTIONS,
            )
        return read, final

    def test_fused_commit_matches_the_materialized_transforms(self):
        inputs = self.inputs()
        base_read, base_final = self.run_scan(False, inputs)
        fused_read, fused_final = self.run_scan(True, inputs)
        self.assertTrue(torch.equal(fused_final, base_final))
        self.assertTrue(torch.equal(fused_read, base_read))

    def test_fused_in_place_commit_matches_the_materialized_transforms(self):
        inputs = self.inputs()
        q, k, v, write, erase, decay, _ = inputs
        pool = torch.randn(6, 2, 64, 64, device="cuda").float() * 0.1
        read_slots = torch.tensor([3, 1], device="cuda", dtype=torch.int64)
        write_slots = torch.tensor([4, 2], device="cuda", dtype=torch.int64)
        outcomes = {}
        for fused in (False, True):
            with patch.dict(
                os.environ, {"MEMT_EXPERIMENT_FUSED_WY_U": "1" if fused else "0"}
            ):
                state_pool = pool.clone()
                read, final = token_memory_packed(
                    q,
                    k,
                    v,
                    decay,
                    write,
                    state_pool,
                    state_pool,
                    erase=erase,
                    read_slots=read_slots,
                    write_slots=write_slots,
                    **OPTIONS,
                )
            self.assertIsNone(final)
            outcomes[fused] = (read, state_pool)
        self.assertTrue(torch.equal(outcomes[True][1], outcomes[False][1]))
        self.assertTrue(torch.equal(outcomes[True][0], outcomes[False][0]))
        # Only the candidates advanced; the readable sources keep their contents.
        self.assertTrue(
            torch.equal(outcomes[True][1][read_slots[0]], pool[read_slots[0]])
        )


if __name__ == "__main__":
    unittest.main()
