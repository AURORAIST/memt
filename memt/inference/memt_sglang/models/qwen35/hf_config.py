"""Register a truthful dense model type, without disguising it as Nano/MoE."""

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from transformers import AutoConfig

from .config import native_fields, parse_memory_config


class MemTQwen35DenseConfig(Qwen3_5TextConfig):
    model_type = "memt_qwen3_5_dense"
    has_no_defaults_at_init = True

    def __init__(self, backbone_configs=None, memt=None, **kwargs):
        source = dict(
            kwargs,
            model_type=self.model_type,
            backbone_configs=backbone_configs,
            memt=memt,
        )
        memory = parse_memory_config(source)
        super().__init__(**native_fields(source))
        self.memory_config = memory

    def to_dict(self):
        fields = super().to_dict()
        fields.pop("memory_config", None)
        return fields


def register_qwen35_config():
    AutoConfig.register("memt_qwen3_5_dense", MemTQwen35DenseConfig, exist_ok=True)
