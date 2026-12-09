"""SGLang registry entry; the HTTP/session implementation is shared unchanged."""

from memt_stack.inference.runtime.server.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_stack.inference.models.qwen2.model import MemTQwen2ForCausalLM

EntryClass = MemTQwen2ForCausalLM
