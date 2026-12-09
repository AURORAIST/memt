"""Dense Qwen3.5 training glue using the author's unchanged MemTMemory.forward.

Only the supervised training loop and native-backbone hooks are adaptations.
The memory equations and initialization come from the pinned published HF code.
"""
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from memt_stack.inference.client import load_chat_format
from memt_stack.inference.models.qwen35.config import parse_memory_config
from memt_stack.training.artifacts import read_json
from memt_stack.training.vendor.memt_nano_hf.modeling_memt import MemTMemory


class Qwen35TrainingModel(nn.Module):
    def __init__(self, checkpoint, seed=42, base=None):
        super().__init__()
        torch.manual_seed(seed)
        checkpoint = Path(checkpoint)
        base = Path(base) if base else Path(__file__).resolve().parents[5] / "models/Qwen3.5-0.8B"
        config = read_json(checkpoint / "config.json")
        self.memory_config = parse_memory_config(config)
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        self.tokenizer.padding_side = "left"
        text = Qwen3_5TextConfig(**config["backbone_configs"]["text_config"])
        self.backbone, loading = Qwen3_5ForCausalLM.from_pretrained(
            base, config=text, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa", output_loading_info=True)
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"Incomplete pretrained Qwen3.5 backbone load: {loading}")
        self.backbone = self.backbone.to("cuda").eval()
        self.backbone.requires_grad_(False)
        self.chat_format, _ = load_chat_format(checkpoint, tokenizer=self.tokenizer,
                                               chat_template_kwargs={"enable_thinking": False})
        self.blocks = {}
        self.states, self.candidate, self.pending, self.phase = {}, {}, {}, "off"
        geometry = self.memory_config
        for index in geometry.layers:
            attention = self.backbone.model.layers[index].self_attn
            block = MemTMemory(config["memt"], geometry.hidden_size, geometry.num_heads,
                               geometry.head_dim, geometry.rms_norm_eps).to("cuda").float()
            attention.add_module("memt", block)
            self.blocks[index] = block
            attention.q_proj.register_forward_pre_hook(self.capture(index))
            attention.o_proj.register_forward_pre_hook(self.inject(index))
        weights = load_file(checkpoint / "memory.safetensors")
        self.load_memory({name.removeprefix("model.language_model.layers.").replace(".self_attn.memt.", ".", 1): value
                          for name, value in weights.items()})

    def capture(self, index):
        def hook(module, args):
            if self.phase not in {"commit", "read"}:
                return
            residual, state = self.blocks[index](args[0], self.states[index], commit=self.phase == "commit")
            self.pending[index] = residual
            if self.phase == "commit":
                self.candidate[index] = state
        return hook

    def inject(self, index):
        def hook(module, args):
            extra = self.pending.pop(index, None)
            return args if extra is None else (args[0] + extra, *args[1:])
        return hook

    def prompt(self, content, answer=None):
        messages = [{"role": "user", "content": content}]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return self.chat_format.render(messages, generation=answer is None, thinking=False)

    def encode_histories(self, histories):
        if len(histories) != 1:
            raise ValueError("The single-GPU recipe uses batch size 1")
        ids = torch.tensor([self.chat_format.document(histories[0])], device="cuda")
        states = {index: torch.zeros((1, block.num_heads, block.head_dim, block.head_dim), device="cuda")
                  for index, block in self.blocks.items()}
        self.phase = "commit"
        try:
            for offset in range(0, ids.shape[1], self.memory_config.chunk_tokens):
                self.states, self.candidate = states, {}
                self.backbone.model(input_ids=ids[:, offset:offset + self.memory_config.chunk_tokens], use_cache=False)
                if set(self.candidate) != set(self.blocks):
                    raise RuntimeError("Not all memory layers executed during native-style commit")
                states = self.candidate
        finally:
            self.states, self.candidate, self.pending, self.phase = {}, {}, {}, "off"
        return states

    @contextmanager
    def reading(self, states):
        self.states, self.phase = states, "read"
        try:
            yield
        finally:
            self.states, self.pending, self.phase = {}, {}, "off"

    def loss(self, rows):
        states = self.encode_histories([row["history"] for row in rows])
        inputs = self.tokenizer([self.prompt(row["question"], row["answer"]) for row in rows],
                                padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        labels = torch.full_like(inputs.input_ids, -100)
        for i, row in enumerate(rows):
            prefix = len(self.tokenizer.encode(self.prompt(row["question"]), add_special_tokens=False))
            start = inputs.input_ids.shape[1] - int(inputs.attention_mask[i].sum()) + prefix
            labels[i, start:] = inputs.input_ids[i, start:]
        with self.reading(states):
            hidden = self.backbone.model(**inputs, use_cache=False).last_hidden_state
        supervised = labels[:, 1:] != -100
        logits = self.backbone.lm_head(hidden[:, :-1][supervised])
        return F.cross_entropy(logits.float(), labels[:, 1:][supervised])

    def memory_parameters(self):
        return [p for block in self.blocks.values() for p in block.parameters()]

    def memory_state_dict(self):
        return {f"{index}.{name}": value.detach().cpu().contiguous() for index, block in self.blocks.items()
                for name, value in block.state_dict().items()}

    def load_memory(self, weights):
        for index, block in self.blocks.items():
            block.load_state_dict({name: weights[f"{index}.{name}"] for name in block.state_dict()}, strict=True)
