"""Real memory blocks loaded from a local trained checkpoint for GPU regression."""

import json

from safetensors.torch import load_file

from memt_stack.inference.models.qwen.layer import QwenMemoryBlock
from memt_stack.inference.models.qwen35.config import parse_memory_config


def load_memory_blocks(checkpoint, *, layer_count=2):
    config = parse_memory_config(json.loads((checkpoint / "config.json").read_text()))
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {filename for key, filename in index.items() if ".memt." in key}
    weights = {}
    for filename in sorted(files):
        weights.update(load_file(str(checkpoint / filename)))
    layers = config.layers if layer_count is None else config.layers[:layer_count]
    blocks = {}
    for layer in layers:
        prefix = f"model.language_model.layers.{layer}.self_attn.memt."
        block = QwenMemoryBlock(config, device="cuda")
        block.load_state_dict(
            {
                key.removeprefix(prefix): value
                for key, value in weights.items()
                if key.startswith(prefix)
            },
            strict=True,
        )
        blocks[layer] = block
    return config, blocks
