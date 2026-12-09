"""Frozen Qwen2 backbone and differentiable reference for released MemT memory.

Single-GPU training adaptation. Native document/query formatting is supplied
by NativeTrainingModel; inference uses the original MemT client and server.
"""
import hashlib
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from memt_stack.inference.models.qwen.config import QwenMemoryConfig
from memt_stack.inference.models.qwen.layer import QwenMemoryBlock

WORKSPACE = Path(__file__).resolve().parents[5]


def normalize(x):
    return (x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)

def read_memory(block, hidden, state):
    batch, length, _ = hidden.shape
    projected = F.linear(hidden, block.in_proj.weight)
    q = projected[..., :block.qkv_rows[0]].reshape(batch, length, block.num_heads, block.head_dim)
    q = normalize(q)
    read = torch.einsum("bthk,bhkv->bthv", q.float(), state) * block.read_scale
    gate = block.g_down(F.linear(hidden, block.in_proj.weight[-block.gate_rank:]))
    return block.o_norm(read.to(hidden.dtype).reshape(-1, block.head_dim), gate.reshape(-1, block.head_dim)).reshape(batch, length, -1)


def backbone_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.backbone.named_parameters():
        if ".memt." not in name:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class MemoryModel(nn.Module):
    def __init__(self, seed=42, layers=(15, 23), base=None):
        super().__init__()
        torch.manual_seed(seed)
        path = Path(base) if base else WORKSPACE / "models/Qwen2.5-0.5B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.backbone = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.backbone.requires_grad_(False)
        config = self.backbone.config
        self.memory_config = QwenMemoryConfig(config.hidden_size, config.num_attention_heads, config.hidden_size // config.num_attention_heads, tuple(layers), config.rms_norm_eps, 64, 2.0)
        self.blocks = {}
        self.phase = "off"
        self.states, self.hidden, self.pending = {}, {}, {}
        for index in layers:
            attention = self.backbone.model.layers[index].self_attn
            block = QwenMemoryBlock(self.memory_config, device="cuda").float()
            self.initialize(block, attention)
            attention.add_module("memt", block)
            self.blocks[index] = block
            attention.q_proj.register_forward_pre_hook(self.capture(index))
            attention.o_proj.register_forward_pre_hook(self.inject(index))

    @torch.no_grad()
    def initialize(self, block, attention):
        for module in block.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
        dim = block.value_dim
        block.in_proj.weight[:dim].copy_(attention.q_proj.weight)
        repeat = block.num_heads // self.backbone.config.num_key_value_heads
        for start, projection in ((dim, attention.k_proj), (2 * dim, attention.v_proj)):
            weight = projection.weight.reshape(-1, block.head_dim, block.hidden_size).repeat_interleave(repeat, dim=0).reshape(dim, block.hidden_size)
            block.in_proj.weight[start:start + dim].copy_(weight)
        block.in_proj.weight[4 * dim:5 * dim].copy_(block.in_proj.weight[3 * dim:4 * dim])
        block.f_down.weight.zero_()
        nn.init.normal_(block.g_down.weight, std=0.001)
        half_life = torch.empty_like(block.decay_bias).uniform_(math.log(2048), math.log(32768)).exp()
        block.decay_bias.copy_(torch.log(torch.expm1(math.log(2) / half_life)))

    def capture(self, index):
        def hook(module, args):
            hidden = args[0]
            if self.phase == "capture":
                self.hidden[index] = hidden.detach()
            elif self.phase == "read":
                self.pending[index] = read_memory(self.blocks[index], hidden, self.states[index])
        return hook

    def inject(self, index):
        def hook(module, args):
            extra = self.pending.pop(index, None)
            return args if extra is None else (args[0] + extra, *args[1:])
        return hook

    def tokenize(self, texts):
        return self.tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")

    def write(self, block, hidden, mask, variant, initial=None):
        batch, length, _ = hidden.shape
        projection = F.linear(hidden, block.in_proj.weight)
        _, k, v = projection[..., :block.qkv_width].split(block.qkv_rows, dim=-1)
        k = k.reshape(batch, length, block.num_heads, block.head_dim)
        k = (k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
        v = v.reshape_as(k)
        erase, write, decay = block._write_gates(projection[..., block._write_gate_slice], batch, length)
        k = (erase.float() * k.float()).to(k.dtype)
        if variant == "no_forget":
            decay = torch.zeros_like(decay)
        elif variant == "fast_forget":
            decay = torch.full_like(decay, -math.log(2) / 16)
        state = torch.zeros(batch, block.num_heads, block.head_dim, block.head_dim, device=hidden.device) if initial is None else initial
        for token in range(length):
            decayed = state * decay[:, token].float().exp().unsqueeze(-1)
            key = k[:, token].float()
            error = (write[:, token] * v[:, token]).float() - torch.einsum("bhk,bhkv->bhv", key, decayed)
            updated = decayed + key.unsqueeze(-1) * error.unsqueeze(-2)
            state = torch.where(mask[:, token, None, None, None].bool(), updated, state)
        return state

    @contextmanager
    def reading(self, states):
        self.states, self.phase = states, "read"
        try:
            yield
        finally:
            self.states, self.pending, self.phase = {}, {}, "off"

    def loss(self, rows):
        states = self.encode_histories([row["history"] for row in rows])
        prefixes = [self.prompt(row["question"]) for row in rows]
        texts = [self.prompt(row["question"], row["answer"]) for row in rows]
        inputs = self.tokenize(texts)
        labels = torch.full_like(inputs.input_ids, -100)
        for i, (prefix, text) in enumerate(zip(prefixes, texts)):
            prefix_length = len(self.tokenizer.encode(prefix, add_special_tokens=False))
            text_length = int(inputs.attention_mask[i].sum())
            start = inputs.input_ids.shape[1] - text_length + prefix_length
            labels[i, start:] = inputs.input_ids[i, start:]
        with self.reading(states):
            hidden = self.backbone.model(**inputs, use_cache=False).last_hidden_state
        supervised = labels[:, 1:] != -100
        logits = self.backbone.lm_head(hidden[:, :-1][supervised])
        return F.cross_entropy(logits.float(), labels[:, 1:][supervised])

    def memory_parameters(self):
        return [p for block in self.blocks.values() for p in block.parameters()]

    def memory_state_dict(self):
        return {f"{index}.{name}": value.detach().cpu().contiguous() for index, block in self.blocks.items() for name, value in block.state_dict().items()}

    def load_memory(self, weights):
        for index, block in self.blocks.items():
            block.load_state_dict({name: weights[f"{index}.{name}"] for name in block.state_dict()}, strict=True)
