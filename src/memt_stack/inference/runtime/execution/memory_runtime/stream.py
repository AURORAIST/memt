# 执行流工具：按设备元数据实际创建流进行分区。

"""Execution-stream helpers."""

import torch


def metadata_stream(device):
    """Partition every device metadata buffer by its actual creation stream."""
    return torch.cuda.current_stream(device) if device.type == "cuda" else None
