# 在 SGLang ModelRunner 上安装 MemT 显存池钩子。

"""Top-level SGLang hook installation."""

from memt_stack.inference import require_sglang
from memt_stack.inference.runtime.server.hooks.memory_pool import (
    install_alloc_memory_pool_hook,
)


def install_sglang_hooks() -> None:
    """Called by the external model package, after the strict version check."""
    require_sglang()
    from sglang.srt.model_executor.model_runner import ModelRunner

    install_alloc_memory_pool_hook(ModelRunner)
