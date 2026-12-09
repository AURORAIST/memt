"""SGLang registry entry using the original MemT runtime hooks."""

from memt_stack.inference.runtime.server.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_stack.inference.models.qwen35.model import MemTQwen35DenseForCausalLM

EntryClass = MemTQwen35DenseForCausalLM
