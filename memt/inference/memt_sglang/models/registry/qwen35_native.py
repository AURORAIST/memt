"""SGLang registry entry using the original MemT runtime hooks."""

from memt_sglang.runtime.server.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_sglang.models.qwen35.model import MemTQwen35DenseForCausalLM

EntryClass = MemTQwen35DenseForCausalLM
