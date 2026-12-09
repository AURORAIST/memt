"""SGLang registry entry; the HTTP/session implementation is shared unchanged."""

from memt_sglang.runtime.server.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_sglang.models.qwen2.model import MemTQwen2ForCausalLM

EntryClass = MemTQwen2ForCausalLM
