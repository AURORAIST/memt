"""Eager baseline: execute independent samples with one shared step lifecycle."""

import torch

from memt_sglang.protocol import SessionError
from memt_sglang.runtime.features import enabled
from memt_sglang.runtime.method import MemoryMethod
from memt_sglang.runtime.plan import StepPlan
from memt_sglang.runtime.prepared import prepare_group
from memt_sglang.runtime.state import StatePool
from memt_sglang.runtime.worker_sessions import WorkerSessions


def _metadata_stream(device):
    """Partition every device metadata buffer by its actual creation stream."""
    return torch.cuda.current_stream(device) if device.type == "cuda" else None


class MemoryRuntime:
    def __init__(self, pool: StatePool):
        self.pool = pool
        self.plan: StepPlan | None = None
        self._layers: set[int] = set()
        self.worker_sessions = WorkerSessions(pool)
        self.kv_sessions = set()
        self.metadata_cache = enabled("METADATA_CACHE")
        self.slot_read = enabled("SLOT_READ")
        self.padded_decode_query = enabled("PADDED_DECODE_QUERY")
        self._prepared_groups = {}

    def begin(self, forward_batch) -> StepPlan:
        if self.plan is not None:
            raise SessionError("Previous step has not finished")
        plan = StepPlan.from_batch(
            forward_batch,
            self.worker_sessions.requests,
            self.worker_sessions.memory_read,
        )
        self.plan = plan
        return plan

    @torch.no_grad()
    def run_layer(
        self,
        layer: int,
        hidden: torch.Tensor,
        output: torch.Tensor,
        method: MemoryMethod,
    ) -> torch.Tensor:
        """Execute prepared samples and fill caller-owned residual rows."""
        plan = self.plan
        if plan is None or layer in self._layers or layer not in self.pool.storage:
            raise SessionError("Each registered memory layer must run once per step")
        if (
            hidden.ndim != 2
            or output.ndim != 2
            or len(hidden) != len(output)
            or len(hidden) < plan.token_count
        ):
            raise ValueError("Expected token-row hidden and residual buffers")
        if hidden.device != output.device or hidden.dtype != output.dtype:
            raise ValueError("Residual buffer must match hidden dtype and device")
        if (
            hidden.numel()
            and output.numel()
            and hidden.untyped_storage().data_ptr()
            == output.untyped_storage().data_ptr()
        ):
            raise ValueError("Residual buffer must not alias hidden states")
        output.zero_()
        self._run_prepared(plan, layer, hidden, output, method)
        self._layers.add(layer)
        return output

    def _run_prepared(
        self, plan: StepPlan, layer, hidden, output, method: MemoryMethod
    ):
        slot_reader = method.packed_query_slots
        if (
            self.padded_decode_query
            and self.slot_read
            and slot_reader is not None
            and plan.samples
            and all(s.decode and s.request.operation == "query" for s in plan.samples)
        ):
            self._run_padded_query(plan, layer, hidden, output, slot_reader)
            return
        baseline_layout = not (self.metadata_cache or self.slot_read)
        for commit in (False, True):
            key = (commit, hidden.device, _metadata_stream(hidden.device))
            if not self.metadata_cache or key not in self._prepared_groups:
                group = prepare_group(
                    plan,
                    hidden.device,
                    commit=commit,
                    slot_read=self.slot_read,
                    contiguous_reads=not baseline_layout,
                )
                if self.metadata_cache:
                    self._prepared_groups[key] = group
            else:
                group = self._prepared_groups[key]
            if group is None:
                continue
            indices = group.indices
            slots = group.slots
            if group.span is not None:
                rows = hidden[slice(*group.span)]
            else:
                assert indices is not None
                rows = hidden.index_select(0, indices)
            if not commit and self.slot_read and slot_reader is not None:
                assert slots is not None
                residual, final = slot_reader(
                    rows,
                    self.pool.storage[layer][:, 0],
                    slots,
                    lengths=group.lengths,
                )
            else:
                # Writers read a copy of their private candidate state. Queries
                # may share a single published snapshot, which readers never mutate.
                states = (
                    self.pool.storage[layer][group.slot_ids[0]]
                    if not baseline_layout and not commit and len(group.slot_ids) == 1
                    else torch.cat(
                        [self.pool.storage[layer][slot] for slot in group.slot_ids]
                    )
                )
                execute = method.update if commit else method.packed_read
                residual, final = execute(
                    rows,
                    states,
                    lengths=list(group.lengths) if baseline_layout else group.lengths,
                    commit=commit,
                    write_states=states,
                )
            if (
                residual.shape != (group.token_count, output.shape[1])
                or residual.dtype != output.dtype
                or (not commit and final is not None)
            ):
                raise RuntimeError("Packed memory output invariant violated")
            if group.span is not None:
                output[slice(*group.span)].copy_(residual)
            else:
                assert indices is not None
                output.index_copy_(0, indices, residual)
            if commit:
                if final is None:
                    raise RuntimeError("Packed commit did not return candidate state")
                assert slots is not None
                self.pool.storage[layer].index_copy_(0, slots, final.unsqueeze(1))

    def _run_padded_query(self, plan: StepPlan, layer, hidden, output, reader):
        """Keep the native decode row geometry in the compiled reference too."""
        key = (False, hidden.device, _metadata_stream(hidden.device))
        if not self.metadata_cache or key not in self._prepared_groups:
            group = prepare_group(
                plan,
                hidden.device,
                commit=False,
                slot_read=True,
            )
            if self.metadata_cache:
                self._prepared_groups[key] = group
        else:
            group = self._prepared_groups[key]
        if group is None:
            return
        group_slots = group.slots
        assert group_slots is not None
        slot_key = (
            "padded_decode",
            hidden.device,
            len(hidden),
            _metadata_stream(hidden.device),
        )
        if not self.metadata_cache or slot_key not in self._prepared_groups:
            slots = torch.full(
                (len(hidden),), -1, dtype=torch.int64, device=hidden.device
            )
            if group.span is not None:
                slots[slice(*group.span)].copy_(group_slots)
            else:
                assert group.indices is not None
                slots.index_copy_(0, group.indices, group_slots)
            if self.metadata_cache:
                self._prepared_groups[slot_key] = slots
        else:
            slots = self._prepared_groups[slot_key]
        residual, final = reader(
            hidden, self.pool.storage[layer][:, 0], slots, lengths=(1,) * len(hidden)
        )
        if (
            final is not None
            or residual.shape != output.shape
            or residual.dtype != output.dtype
        ):
            raise RuntimeError("Padded read-only decode invariant violated")
        output.copy_(torch.where(slots[:, None] >= 0, residual, 0))

    def finish(self, success: bool) -> None:
        if self.plan is None:
            raise SessionError("No active memory step")
        try:
            if not success:
                return
            if self.plan.samples and self._layers != self.pool.storage.keys():
                raise SessionError("Not all memory layers executed")
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                    )
        finally:
            self.plan = None
            self._layers.clear()
            self._prepared_groups = {}
