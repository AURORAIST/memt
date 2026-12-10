# 合并等待配置：由环境变量解析等待毫秒与目标批量。

"""Query coalescing configuration."""

import math
import os
from dataclasses import dataclass

PREFIX = "MEMT_EXPERIMENT_QUERY_COALESCE_"


@dataclass(frozen=True)
class CoalescingConfig:
    wait_ms: float
    target_requests: int = 4
    target_tokens: int = 4096

    def __post_init__(self):
        if not math.isfinite(self.wait_ms) or self.wait_ms <= 0:
            raise ValueError("Query coalescing wait must be finite and positive")
        if type(self.target_requests) is not int or self.target_requests < 1:
            raise ValueError("Query coalescing request target must be positive")
        if type(self.target_tokens) is not int or self.target_tokens < 1:
            raise ValueError("Query coalescing token target must be positive")


def config_from_env():
    wait_ms = float(os.environ.get(PREFIX + "MS", "0"))
    if wait_ms == 0:
        return None
    return CoalescingConfig(
        wait_ms,
        int(os.environ.get(PREFIX + "REQUESTS", "4")),
        int(os.environ.get(PREFIX + "TOKENS", "4096")),
    )
