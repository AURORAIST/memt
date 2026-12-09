"""Dense Qwen3.5 geometry, with the published MemT memory configuration."""

from copy import deepcopy

from memt_stack.inference.models.common.hf_config import validate_fixed_fields
from memt_stack.inference.models.qwen.config import (
    FIXED_QWEN_MEMORY_CONFIG,
    QWEN_MEMORY_SIZE_FIELDS,
    QwenMemoryConfig,
)


def parse_memory_config(config):
    fields = config if isinstance(config, dict) else config.to_dict()
    if fields.get("model_type") != "memt_qwen3_5_dense":
        raise ValueError("Expected explicitly labeled dense Qwen3.5 adaptation")
    backbone, memory = fields["backbone_configs"], fields["memt"]
    text = backbone["text_config"]
    if (
        backbone.get("model_type") != "qwen3_5"
        or text.get("model_type") != "qwen3_5_text"
    ):
        raise ValueError(
            "Dense adaptation requires the original dense Qwen3.5 configuration"
        )
    if text.get("quantization_config") or text.get("dtype") != "bfloat16":
        raise ValueError("This native MemT profile requires unquantized BF16 weights")
    validate_fixed_fields(
        memory,
        FIXED_QWEN_MEMORY_CONFIG,
        section="memt",
        exact=True,
        variable_fields=QWEN_MEMORY_SIZE_FIELDS,
    )
    heads = text["num_attention_heads"]
    if memory["num_memory_heads"] != heads or memory["num_kv_heads"] != heads:
        raise ValueError("Memory heads must match original full-attention query heads")
    layers = tuple(
        i
        for i in range(text["num_hidden_layers"])
        if (i + 1) % text["full_attention_interval"] == 0
    )
    return QwenMemoryConfig(
        text["hidden_size"],
        heads,
        text["head_dim"],
        layers,
        text["rms_norm_eps"],
        memory["chunk_tokens"],
        memory["output_gate_softcap_limit"],
    )


def native_fields(source):
    result = deepcopy(source["backbone_configs"]["text_config"])
    result.pop("model_type", None)
    result.update(
        {
            key: value
            for key, value in source.items()
            if key not in ("model_type", "architectures", "backbone_configs")
        }
    )
    result.update(
        architectures=["MemTQwen35DenseForCausalLM"],
        backbone_configs=source["backbone_configs"],
        torch_dtype="bfloat16",
        mtp_num_hidden_layers=0,
    )
    return result
