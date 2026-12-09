"""Small state pools, batches and deterministic compute shared by runtime tests."""

from types import SimpleNamespace

import torch

from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.paged import PagedStatePool


def pool():
    return StatePool(
        {2: (1, 1, 2, 2), 5: (1, 1, 2, 2)},
        max_sessions_per_rank=3,
        max_inflight_commits_per_rank=2,
        device="cpu",
    )


def execution_pool():
    return PagedStatePool(
        {2: (1, 1, 2, 2), 5: (1, 1, 2, 2)},
        max_sessions_per_rank=3,
        max_inflight_commits_per_rank=2,
        device="cpu",
    )


class Mode:
    def __init__(self, decode=False, idle=False):
        self.decode, self.idle = decode, idle

    def is_decode(self):
        return self.decode

    def is_idle(self):
        return self.idle

    def is_extend(self):
        return not self.decode and not self.idle


def batch(rids, lengths=None, *, decode=False, idle=False):
    lengths = lengths or [1] * len(rids)
    return SimpleNamespace(
        rids=rids,
        forward_mode=Mode(decode, idle),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=[0] * len(rids),
    )


def slot(sessions, handle):
    """Tests seed or inspect payloads, which needs a usable GPU copy."""
    sessions.states.materialize(handle)
    return sessions.states.resolve(handle).physical.slot_id


class Compute:
    """Read the old snapshot, then update only each sample's own candidate."""

    def named_parameters(self):
        return ()

    def packed(self, hidden, states, *, lengths, commit, write_states):
        rows, finals, offset = [], [], 0
        for i, length in enumerate(lengths):
            sample = hidden[offset : offset + length]
            rows.append(sample + states[i].mean())
            finals.append(write_states[i] + sample.sum() if commit else states[i])
            offset += length
        return torch.cat(rows), torch.stack(finals) if commit else None
