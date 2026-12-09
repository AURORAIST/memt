"""Geometry adaptation; memory mathematics remains the released Stable GDN-2."""

from copy import deepcopy

from memt_stack.inference.models.common.hf_config import validate_fixed_fields
from memt_stack.inference.models.qwen.config import FIXED_QWEN_MEMORY_CONFIG, QwenMemoryConfig


def parse_memory_config(config):
    fields = config if isinstance(config, dict) else config.to_dict()
    if fields.get("model_type") != "memt_qwen2":
        raise ValueError("Expected an explicitly labeled memt_qwen2 adaptation")
    backbone, memory = fields["backbone_configs"], fields["memt"]
    if backbone.get("model_type") != "qwen2":
        raise ValueError("Qwen2 adaptation requires the Qwen2 backbone")
    validate_fixed_fields(
        memory,
        FIXED_QWEN_MEMORY_CONFIG,
        section="memt",
        exact=True,
        variable_fields=(
            "memory_layers",
            "num_memory_heads",
            "num_kv_heads",
            "chunk_tokens",
            "output_gate_softcap_limit",
        ),
    )
    heads, hidden = backbone["num_attention_heads"], backbone["hidden_size"]
    layers = tuple(memory["memory_layers"])
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(
            type(i) is not int or not 0 <= i < backbone["num_hidden_layers"]
            for i in layers
        )
    ):
        raise ValueError("Invalid memory_layers")
    if (
        hidden % heads
        or memory["num_memory_heads"] != heads
        or memory["num_kv_heads"] != heads
    ):
        raise ValueError("Memory requires one full head per attention query head")
    return QwenMemoryConfig(
        hidden,
        heads,
        hidden // heads,
        layers,
        backbone["rms_norm_eps"],
        memory["chunk_tokens"],
        memory["output_gate_softcap_limit"],
    )


def native_fields(source):
    result = deepcopy(source["backbone_configs"])
    result.pop("model_type", None)
    result.update(
        {
            key: value
            for key, value in source.items()
            if key not in ("model_type", "architectures", "backbone_configs")
        }
    )
    result.update(
        architectures=["Qwen2ForCausalLM"], backbone_configs=source["backbone_configs"]
    )
    return result
