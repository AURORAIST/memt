"""Native SGLang Qwen2 plus the existing MemT runtime and released memory block."""

import re

import torch
from sglang.srt.models.qwen2 import Qwen2ForCausalLM

from memt_stack.inference.models.qwen.integration import QwenMemoryHooks
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock


class Qwen2MemoryHooks(QwenMemoryHooks):
    def __init__(self, model, blocks):
        self.model, self.blocks, self.pending, self.handles = model, blocks, {}, []
        eager = self.setup_execution(dp_attention=False)
        for index, block in blocks.items():
            attention = model.model.layers[index].self_attn
            if (
                attention.num_heads != block.num_heads
                or attention.head_dim != block.head_dim
            ):
                raise ValueError(
                    "Qwen2 adaptation currently supports matching TP1 heads only"
                )
            attention.attn_tp_rank, attention.attn_tp_size = 0, 1
            attention.add_module("memt", block)
            self.handles.append(
                attention.qkv_proj.register_forward_pre_hook(
                    eager(self._prepare(index, attention)), with_kwargs=True
                )
            )
            self.handles.append(
                attention.o_proj.register_forward_pre_hook(eager(self._inject(index)))
            )


class MemTQwen2ForCausalLM(Qwen2ForCausalLM):
    fall_back_to_pt_during_load = False

    def __init__(self, config, quant_config=None, prefix=""):
        if quant_config is not None:
            raise ValueError(
                "The Qwen2 baseline adaptation uses BF16, without quantization"
            )
        super().__init__(config, quant_config=None, prefix=prefix)
        self._memory_config = config.memory_config
        self.memt_state_shapes = config.memory_config.state_shapes
        self._memory_loaded = False

    def load_weights(self, weights):
        if self._memory_loaded:
            raise ValueError("Memory hot reload is unsupported")
        blocks = {
            index: QwenMemoryBlock(
                self._memory_config,
                device=self.model.layers[index].self_attn.o_proj.weight.device,
            )
            for index in self._memory_config.layers
        }
        tensors = {index: {} for index in blocks}

        def body():
            for name, value in weights:
                match = re.fullmatch(
                    r"model\.layers\.(\d+)\.self_attn\.memt\.(.+)", name
                )
                if match:
                    index = int(match[1])
                    if index not in tensors or match[2] in tensors[index]:
                        raise ValueError(f"Unexpected/duplicate memory weight: {name}")
                    tensors[index][match[2]] = value
                else:
                    yield name, value

        super().load_weights(body())
        for index, block in blocks.items():
            block.load_state_dict(tensors[index], strict=True)
        self._memory_hooks = Qwen2MemoryHooks(self, blocks)
        self._memory_loaded = True

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if not self._memory_loaded:
            raise RuntimeError("Memory weights have not been loaded")
        return self._memory_hooks.forward(
            super().forward,
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )
