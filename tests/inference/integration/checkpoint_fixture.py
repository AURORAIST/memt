"""Strict real memory-block loading from Qwen or DeepSeek checkpoint shards.

Only selected memory tensors are loaded, never the full backbone shards.
No random weights or missing-key fallback can enter the checkpoint oracle.
"""
import json
from collections import defaultdict

from safetensors import safe_open


def load_memory_blocks(checkpoint, *, layer_count=2):
    fields = json.loads((checkpoint / "config.json").read_text())
    if fields.get("model_type") == "memt_deepseek_v4":
        from memt_stack.inference.models.deepseek.config import parse_memory_config
        from memt_stack.inference.models.deepseek.layer import DeepSeekMemoryBlock
        from memt_stack.inference.models.deepseek.weights import classify_memory

        block_type = DeepSeekMemoryBlock
    else:
        from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
        from memt_stack.inference.models.qwen35.config import parse_memory_config

        block_type = QwenMemoryBlock

        def classify_memory(key):
            prefix = "model.language_model.layers."
            if key.startswith(prefix) and ".self_attn.memt." in key:
                layer, parameter = key.removeprefix(prefix).split(".self_attn.memt.", 1)
                return int(layer), parameter
            return None

    config = parse_memory_config(fields)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    layers = tuple(config.layers if layer_count is None else config.layers[:layer_count])
    if not layers:
        raise ValueError("Checkpoint has no selected memory layers")
    by_file = defaultdict(list)
    weights = {layer: {} for layer in layers}
    names = set()
    for key, filename in index.items():
        binding = classify_memory(key)
        if binding is None or binding[0] not in weights:
            continue
        layer, parameter = binding
        if (layer, parameter) in names:
            raise ValueError(f"Duplicate checkpoint memory parameter: {layer}/{parameter}")
        names.add((layer, parameter))
        by_file[filename].append((key, layer, parameter))
    for filename, entries in sorted(by_file.items()):
        with safe_open(str(checkpoint / filename), framework="pt", device="cpu") as shard:
            for key, layer, parameter in entries:
                weights[layer][parameter] = shard.get_tensor(key)
    blocks = {}
    for layer in layers:
        block = block_type(config, device="cuda")
        block.load_state_dict(weights.pop(layer), strict=True)
        blocks[layer] = block.eval()
    return config, blocks
