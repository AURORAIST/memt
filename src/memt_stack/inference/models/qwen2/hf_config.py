"""HF configuration registration for the disclosed small-model adaptation."""

from transformers import AutoConfig, Qwen2Config

from .config import native_fields, parse_memory_config


class MemTQwen2Config(Qwen2Config):
    model_type = "memt_qwen2"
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


def register_qwen2_config():
    AutoConfig.register("memt_qwen2", MemTQwen2Config, exist_ok=True)
