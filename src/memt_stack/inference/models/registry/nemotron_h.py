# Pro 的 SGLang 注册入口。
# 先安装运行时钩子，再用 EntryClass 暴露 Nemotron 模型类。

"""SGLang registry entry for MemT-1.0-Pro."""

from memt_stack.inference.runtime.server.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_stack.inference.models.nemotron.model import MemTNemotronHForCausalLM

EntryClass = MemTNemotronHForCausalLM
