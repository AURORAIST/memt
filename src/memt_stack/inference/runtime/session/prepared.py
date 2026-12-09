# 为一次前向整理可跨层复用的 token 行索引、记忆槽号和每个会话的输入长度。

"""Per-forward immutable token/slot metadata shared across memory layers."""

from dataclasses import dataclass

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.types import StateHandle


@dataclass(frozen=True, slots=True)
class ResolvedStateBinding:
    """One request's admitted source and, for commits, its write destination."""

    handle: StateHandle
    slot_id: int
    slot_generation: int
    content_version: int
    write_handle: StateHandle | None = None
    write_slot_id: int | None = None
    write_slot_generation: int | None = None


@dataclass(frozen=True)
class PreparedGroup:
    slot_ids: tuple[int, ...]
    write_slot_ids: tuple[int, ...] | None
    lengths: tuple[int, ...]
    indices: torch.Tensor | None
    span: tuple[int, int] | None
    slots: torch.Tensor | None
    write_slots: torch.Tensor | None
    token_count: int
    state_handles: tuple[StateHandle, ...]
    slot_generations: tuple[int, ...]
    state_versions: tuple[int, ...]


def prepare_group(
    plan, sessions, device, *, resolved_states, commit, slot_read, contiguous_reads=True
):
    samples = tuple(
        sample
        for sample in plan.samples
        if (sample.request.operation == "commit") == commit
        and (commit or sessions.memory_read[sample.request.session])
    )
    if not samples:
        return None
    bindings = tuple(resolved_states[sample.request.rid] for sample in samples)
    slot_ids = tuple(binding.slot_id for binding in bindings)
    lengths = tuple(sample.stop - sample.start for sample in samples)
    contiguous = (
        contiguous_reads
        and not commit
        and all(a.stop == b.start for a, b in zip(samples, samples[1:]))
    )
    span = (samples[0].start, samples[-1].stop) if contiguous else None
    indices = (
        None
        if span is not None
        else torch.cat(
            [
                torch.arange(sample.start, sample.stop, device=device)
                for sample in samples
            ]
        )
    )
    slots = (
        torch.tensor(slot_ids, device=device, dtype=torch.int64)
        if commit or slot_read
        else None
    )
    write_slot_ids = (
        tuple(binding.write_slot_id for binding in bindings) if commit else None
    )
    if commit and any(slot is None for slot in write_slot_ids):
        raise SessionError("Commit requires an exclusive write destination")
    write_slots = (
        None
        if write_slot_ids is None
        else torch.tensor(write_slot_ids, device=device, dtype=torch.int64)
    )
    return PreparedGroup(
        slot_ids,
        write_slot_ids,
        lengths,
        indices,
        span,
        slots,
        write_slots,
        sum(lengths),
        tuple(binding.handle for binding in bindings),
        tuple(binding.slot_generation for binding in bindings),
        tuple(binding.content_version for binding in bindings),
    )
