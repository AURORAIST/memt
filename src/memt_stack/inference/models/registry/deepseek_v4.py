# Flash 的 SGLang 注册入口。
# 先安装运行时钩子，再用 EntryClass 暴露 DeepSeek 模型类。

"""SGLang registry entry for the DeepSeek memory model."""

from memt_stack.inference.runtime.server.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_stack.inference.models.deepseek.model import MemTDeepseekV4ForCausalLM

EntryClass = MemTDeepseekV4ForCausalLM
