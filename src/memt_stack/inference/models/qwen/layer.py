# 实现 Nano 的记忆投影、门控和 RMS 归一化。提问读取固定状态，提交另外计算更新后的状态。

"""Full-head replicated memory; numerical methods come from the release."""

import torch
from torch import nn
from torch.nn import functional as F

from memt_stack.inference.models.common.packed import validate_packed_inputs
from memt_stack.inference.models.common.page_access import validate_page_inputs
from memt_stack.inference.models.qwen.ops.normalization import l2norm
from memt_stack.inference.models.qwen.ops.packed import token_memory_packed
from memt_stack.inference.models.qwen.ops.query_plan import query_plan
from memt_stack.inference.models.qwen.ops.read import memt_gdn2_read_fwd
from memt_stack.inference.models.qwen.ops.reference import (
    commit_scan as reference_commit_scan,
)
from memt_stack.inference.models.qwen.ops.reference import (
    reference_l2norm,
    snapshot_read,
    validate_reference_inputs,
)
from memt_stack.inference.models.qwen.ops.slot_read import (
    slot_snapshot_read,
)


class MemTRMSNormGated(nn.Module):
    def __init__(self, hidden_size, *, eps, output_gate_softcap_limit):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.output_gate_softcap_limit = float(output_gate_softcap_limit)

    def forward(self, hidden_states, gate):
        from memt_stack.inference.runtime.features import enabled

        if enabled("NANO_COMPILE"):
            from .ops.compiled_tensor_ops import resolve_gated_rms_norm

            return resolve_gated_rms_norm()(
                hidden_states,
                gate,
                self.weight,
                self.variance_epsilon,
                self.output_gate_softcap_limit,
            )
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        gate_value = F.silu(gate.to(torch.float32))
        limit = self.output_gate_softcap_limit
        gate_value = limit * torch.tanh(gate_value / limit)
        return (hidden_states * gate_value).to(input_dtype)


class QwenMemoryBlock(nn.Module):
    # Capability flag consumed by MemTMatrixAdapter to enable opt-in TILED
    # head-subset streaming. NemotronMemoryBlock inherits this.
    supports_tiled_window = True

    def __init__(self, memory_config, *, device=None):
        super().__init__()
        hidden_size, num_heads, head_dim = (
            memory_config.hidden_size,
            memory_config.num_heads,
            memory_config.head_dim,
        )
        self.chunk_tokens = memory_config.chunk_tokens
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.gate_rank = getattr(memory_config, "gate_rank", head_dim)
        self.value_dim = num_heads * head_dim
        self.read_scale = head_dim**-0.5
        self.qkv_rows = (num_heads * head_dim,) * 3
        erase_write_rows = (num_heads * head_dim,) * 2
        self.gate_rows = (*erase_write_rows, self.gate_rank, self.gate_rank)
        self.in_proj_rows = self.qkv_rows + self.gate_rows
        self.qkv_width = sum(self.qkv_rows)
        self.write_gate_rows = self.gate_rows[:-1]
        self._write_gate_slice = slice(
            self.qkv_width, self.qkv_width + sum(self.write_gate_rows)
        )
        self.in_proj = nn.Linear(hidden_size, sum(self.in_proj_rows), bias=False)
        self.f_down = nn.Linear(self.gate_rank, num_heads * head_dim, bias=False)
        self.g_down = nn.Linear(self.gate_rank, num_heads * head_dim, bias=False)
        self.decay_scale_log = nn.Parameter(torch.zeros(num_heads))
        self.decay_bias = nn.Parameter(torch.zeros(num_heads * head_dim))
        self.o_norm = MemTRMSNormGated(
            head_dim,
            eps=memory_config.rms_norm_eps,
            output_gate_softcap_limit=memory_config.output_gate_softcap,
        )
        # All parameters are replaced by strict HF loading before model attachment.
        self.to(device=device, dtype=torch.bfloat16)
        self.eval()

    def _log_decay(self, decay_latent):
        gate = F.softplus(self.f_down(decay_latent).float() + self.decay_bias)
        return -self.decay_scale_log.float().exp().view(self.num_heads, 1) * gate.view(
            *gate.shape[:-1], self.num_heads, -1
        )

    def _write_gates(self, gates, batch, seq_len):
        num_heads, head_dim = self.num_heads, self.head_dim
        *write_gates, decay_latent = torch.split(gates, self.write_gate_rows, dim=-1)
        log_decay = self._log_decay(decay_latent)
        erase = (
            torch.exp(0.5 * F.logsigmoid(write_gates[0].float()))
            .to(write_gates[0].dtype)
            .view(batch, seq_len, num_heads, head_dim)
        )
        write = write_gates[1].sigmoid().view(batch, seq_len, num_heads, head_dim)
        log_decay = log_decay.view(batch, seq_len, num_heads, -1)
        return erase, write, log_decay

    @staticmethod
    def _symmetric_inputs(q, k, erase_sqrt):
        query_normalized, key_normalized = (
            l2norm(q.contiguous()),
            l2norm(k.contiguous()),
        )
        key_scaled = (erase_sqrt.float() * key_normalized.float()).to(k.dtype)
        return query_normalized, key_scaled, torch.ones_like(erase_sqrt)

    @torch.no_grad()
    def packed(
        self,
        hidden_states,
        read_states,
        *,
        lengths,
        commit,
        write_states,
    ):
        if hidden_states.device.type != "cuda":
            # Same algebra without kernels; the CPU state pool stores FP32.
            return self._reference_packed(
                hidden_states, read_states, lengths=lengths, commit=commit
            )
        validate_packed_inputs(self, hidden_states, read_states, write_states, lengths)
        return self._compute_packed(
            hidden_states,
            read_states,
            lengths=lengths,
            commit=commit,
            write_states=write_states,
        )

    @torch.no_grad()
    def _reference_packed(self, hidden_states, states, *, lengths, commit):
        validate_reference_inputs(self, hidden_states, states, lengths)
        hidden_batch = hidden_states.unsqueeze(0)
        weight, dim = self.in_proj.weight, self.head_dim
        q, k, v = F.linear(hidden_batch, weight[: self.qkv_width]).split(
            self.qkv_rows, dim=-1
        )
        q, k, v = [
            projection.view(1, len(hidden_states), self.num_heads, dim)
            for projection in (q, k, v)
        ]
        output_gate = self.g_down(F.linear(hidden_batch, weight[-self.gate_rank :]))
        if not commit:
            read = snapshot_read(
                reference_l2norm(q).squeeze(0), states, lengths, self.read_scale
            )
            return self._reference_output(read, output_gate), None
        erase, write, log_decay = self._write_gates(
            F.linear(hidden_batch, weight[self._write_gate_slice]),
            1,
            len(hidden_states),
        )
        # The erase gate is folded into the key, as the serving path does.
        key = (reference_l2norm(k).float() * erase.float()).to(k.dtype)
        read, next_state = reference_commit_scan(
            reference_l2norm(q).squeeze(0),
            key.squeeze(0),
            v.squeeze(0),
            write.squeeze(0),
            log_decay.squeeze(0),
            states,
            lengths,
            scale=self.read_scale,
            chunk_tokens=self.chunk_tokens,
        )
        return self._reference_output(read, output_gate), next_state

    def _reference_output(self, read, output_gate):
        dim = self.head_dim
        output = self.o_norm(read.reshape(-1, dim), output_gate.reshape(-1, dim))
        return output.view(len(read), self.value_dim)

    def _compute_packed(
        self,
        hidden_states,
        read_states,
        *,
        lengths,
        commit,
        write_states,
        read_slots=None,
        write_slots=None,
        paged=False,
    ):
        hidden_batch = hidden_states.unsqueeze(0)
        weight, dim = self.in_proj.weight, self.head_dim
        q, k, v = F.linear(hidden_batch, weight[: self.qkv_width]).split(
            self.qkv_rows, dim=-1
        )
        q, k, v = [
            projection.view(1, len(hidden_states), self.num_heads, dim)
            for projection in (q, k, v)
        ]
        output_gate = self.g_down(F.linear(hidden_batch, weight[-self.gate_rank :]))
        if not commit:
            # Read fixed snapshots with the released tiled reduction order.
            # Preserve QKV GEMM layout; a q-only GEMM can change rounding.
            q = l2norm(q.contiguous())
            # Queries only need immutable reader tiles, not write-event metadata.
            # Cache by CPU lengths and CUDA stream, preserving the reader kernel.
            plan = query_plan(lengths, hidden_states.device)
            if paged:
                read = slot_snapshot_read(
                    q,
                    read_states,
                    plan,
                    self.read_scale,
                    out_dtype=v.dtype,
                    state_slots=read_slots,
                    paged=True,
                    value_dim=self.head_dim,
                )
            else:
                read = memt_gdn2_read_fwd(
                    q, read_states, plan, self.read_scale, out_dtype=v.dtype
                )
            output = self.o_norm(read.reshape(-1, dim), output_gate.reshape(-1, dim))
            return output.view(len(hidden_states), self.value_dim), None
        erase, write, log_decay = self._write_gates(
            F.linear(hidden_batch, weight[self._write_gate_slice]),
            1,
            len(hidden_states),
        )
        q, k, erase = self._symmetric_inputs(q, k, erase)
        read, next_state = token_memory_packed(
            q,
            k,
            v,
            log_decay,
            write,
            read_states,
            write_states,
            erase=erase,
            lengths=lengths,
            scale=self.read_scale,
            chunk_tokens=self.chunk_tokens,
            read_slots=read_slots,
            write_slots=write_slots,
            paged=paged,
        )
        output = self.o_norm(read.reshape(-1, dim), output_gate.reshape(-1, dim))
        return output.view(len(hidden_states), self.value_dim), next_state

    @torch.no_grad()
    def packed_commit_pages(self, hidden_states, read_pages, write_pages, *, lengths):
        validate_page_inputs(self, hidden_states, read_pages, lengths, write_pages)
        return self._compute_packed(
            hidden_states,
            read_pages,
            lengths=lengths,
            commit=True,
            write_states=read_pages,
            read_slots=read_pages,
            write_slots=write_pages,
            paged=True,
        )

    @torch.no_grad()
    def packed_query_pages(self, hidden_states, read_pages, *, lengths):
        validate_page_inputs(self, hidden_states, read_pages, lengths)
        return self._compute_packed(
            hidden_states,
            read_pages,
            lengths=lengths,
            commit=False,
            write_states=None,
            read_slots=read_pages,
            paged=True,
        )

    def query_capture_constants(self, lengths):
        """Strong graph owners outlive the bounded per-stream plan cache."""
        return (query_plan(lengths, self.in_proj.weight.device),)

    def forward(self, hidden_states, initial_state, *, commit):
        """Single-request entry; serving calls packed() for batched samples."""
        return self.packed(
            hidden_states,
            initial_state,
            lengths=[len(hidden_states)],
            commit=commit,
            write_states=initial_state,
        )
