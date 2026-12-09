# 复用 Nano 的 Stable GDN-2 计算，按 Pro 配置的门控投影维度构造 CUDA 记忆层。

"""Dense-v1 memory shares Nano's stable-GDN2 math with an explicit gate rank."""

import torch

from memt_stack.inference.models.qwen.layer import QwenMemoryBlock


class NemotronMemoryBlock(QwenMemoryBlock):
    def __init__(self, memory_config, *, device):
        if torch.device(device).type != "cuda":
            raise ValueError("Nemotron memory requires CUDA")
        # All initialization and subsequent computation stay on the target GPU.
        with torch.device(device):
            super().__init__(memory_config, device=device)
