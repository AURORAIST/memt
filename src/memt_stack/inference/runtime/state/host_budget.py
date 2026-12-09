"""Explicit host capacity limits and allocation preflight, independent of CUDA."""

import logging
from dataclasses import dataclass

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.state.geometry import StateGeometry

try:
    import resource
except ImportError:  # Windows: RLIMIT_MEMLOCK is POSIX-only
    resource = None

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HostPoolConfig:
    capacity: int
    max_bytes: int
    reserve_bytes: int = 1 << 30
    staging_bytes: int | None = None
    backing_path: str | None = None

    def __post_init__(self):
        for name in ("capacity", "max_bytes", "reserve_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "reserve_bytes" else 1):
                raise ValueError(f"HostPoolConfig.{name} has an invalid integer value")
        staging = self.staging_bytes
        if staging is None:
            # Backing is pageable; only a bounded window is pinned for transfers.
            staging = (min(64 << 20, self.max_bytes) // 4) * 4
        if type(staging) is not int or staging < 0 or staging % 4 != 0:
            raise ValueError("HostPoolConfig.staging_bytes must align to FP32 elements")
        if staging > self.max_bytes:
            raise ValueError("Host staging must fit inside the declared host budget")
        if self.backing_path is not None and (
            not isinstance(self.backing_path, str) or not self.backing_path
        ):
            raise ValueError("HostPoolConfig.backing_path must be a non-empty string")
        object.__setattr__(self, "staging_bytes", staging)


@dataclass(frozen=True)
class HostMemorySnapshot:
    available_bytes: int
    memlock_soft: int
    memlock_hard: int


@dataclass(frozen=True)
class HostPoolBudget:
    requested_bytes: int
    staging_bytes: int
    max_bytes: int
    reserve_bytes: int
    memory: HostMemorySnapshot
    disk_available_bytes: int | None = None


def observe_host_memory() -> HostMemorySnapshot:
    import psutil

    if resource is not None:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    else:
        # Windows has no mlock rlimit; the pinned allocation itself is the
        # authoritative bound. Report generous sentinels diagnostically.
        soft, hard = 2**63 - 1, 2**63 - 1
    return HostMemorySnapshot(psutil.virtual_memory().available, soft, hard)


def preflight_host_pool(
    geometry: StateGeometry,
    config: HostPoolConfig,
    *,
    memory: HostMemorySnapshot | None = None,
) -> HostPoolBudget:
    requested = config.capacity * geometry.state_bytes
    if requested > config.max_bytes:
        raise CapacityError(
            f"Host state pool needs {requested} bytes, exceeding its "
            f"explicit budget of {config.max_bytes} bytes"
        )
    memory = observe_host_memory() if memory is None else memory
    if config.backing_path is not None:
        # An SSD-backed pool is bounded by its file, not by free DRAM: the page
        # cache holds the hot window and evicts the rest to disk.
        available = _disk_available(config.backing_path)
        if requested + config.reserve_bytes > available:
            raise CapacityError(
                f"SSD-backed host pool needs {requested} bytes plus "
                f"{config.reserve_bytes} reserved bytes; only {available} bytes "
                f"are available under {config.backing_path}"
            )
    elif requested + config.reserve_bytes > memory.available_bytes:
        raise CapacityError(
            f"Host state pool needs {requested} bytes plus {config.reserve_bytes} "
            f"reserved bytes; only {memory.available_bytes} bytes are available"
        )
    # CUDA pinning is not bounded identically to mlock(2). Report RLIMIT_MEMLOCK
    # diagnostically; the real pinned allocation is the authoritative check.
    logger.info(
        "MemT host pool preflight: pageable_bytes=%d, staging_bytes=%d, budget=%d, "
        "available=%d, reserve=%d, memlock soft=%d hard=%d, backing=%s",
        requested,
        config.staging_bytes,
        config.max_bytes,
        memory.available_bytes,
        config.reserve_bytes,
        memory.memlock_soft,
        memory.memlock_hard,
        config.backing_path or "dram",
    )
    return HostPoolBudget(
        requested,
        config.staging_bytes,
        config.max_bytes,
        config.reserve_bytes,
        memory,
        None if config.backing_path is None else _disk_available(config.backing_path),
    )


def _disk_available(path: str) -> int:
    import os
    import shutil

    target = path
    while not os.path.exists(target):
        parent = os.path.dirname(target)
        if parent == target:
            break
        target = parent
    return shutil.disk_usage(target).free
