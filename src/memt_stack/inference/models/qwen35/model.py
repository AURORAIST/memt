"""Swap only the native backbone constructor; inherit released MemT execution."""

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.runtime_context import get_server_args
from torch import nn

from memt_stack.inference.models.qwen.model import MemTQwen3_5MoeForCausalLM


class MemTQwen35DenseForCausalLM(MemTQwen3_5MoeForCausalLM):
    """The release's loaders, memory hooks and forward path are inherited intact."""

    def __init__(self, config, quant_config=None, prefix=""):
        nn.Module.__init__(self)
        if quant_config is not None:
            raise ValueError("The native dense profile uses BF16 weights")
        self._memory_config = config.memory_config
        self.memt_state_shapes = self._memory_config.state_shapes
        self._memory_loaded = False
        self.config = config
        fields = config.to_dict()
        fields.pop("model_type", None)
        fields.pop("text_config", None)
        native_config = Qwen3_5TextConfig(**fields)
        self.model = Qwen3_5ForCausalLM(
            native_config, quant_config=None, prefix=f"{prefix}.model".lstrip(".")
        )
        self.lm_head = (
            self.model.embed_tokens
            if config.tie_word_embeddings
            else ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                prefix=f"{prefix}.lm_head".lstrip("."),
                use_attn_tp_group=get_server_args().enable_dp_lm_head,
            )
        )
        self.logits_processor = LogitsProcessor(config)
