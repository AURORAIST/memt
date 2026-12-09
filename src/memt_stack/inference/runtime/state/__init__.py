# 逻辑与物理记忆状态机：类型、槽位、拷贝、迁移、快照与生命周期。
# 本文件只提供懒加载的公共导出，具体职责见同目录下的单一职责模块。

"""Logical state identity plus its GPU/host physical representation.

Public entry points:

- ``types``: ``StateHandle``/``StateRecord`` and the distinct lease types.
- ``geometry``: immutable layer shapes and exact FP32 capacity accounting.
- ``device``/``host``: fixed GPU and pinned-host tensor pools.
- ``registry``: the authoritative metadata and transition gate.
- ``storage``/``reclamation``: allocation, cloning and retryable cleanup.
- ``transfer``: asynchronous H2D/D2H ownership and completion tickets.
- ``snapshot``/``safetensors``: memory-only file format and adaptation.

Exports are resolved lazily so that the pure metadata modules (``types``,
``versions``, ``geometry``, ``transitions``) remain importable without torch.
"""

from importlib import import_module

_LAZY = {
    "PhysicalSlotLease": ("memt_stack.inference.runtime.state.types", "PhysicalSlotLease"),
    "StateHandle": ("memt_stack.inference.runtime.state.types", "StateHandle"),
    "StatePool": ("memt_stack.inference.runtime.state.device", "StatePool"),
    "StateRecord": ("memt_stack.inference.runtime.state.types", "StateRecord"),
    "StateRegistry": ("memt_stack.inference.runtime.state.registry", "StateRegistry"),
    "state_bytes_per_session": (
        "memt_stack.inference.runtime.state.geometry",
        "state_bytes_per_session",
    ),
    "state_locked": ("memt_stack.inference.runtime.state.registry", "state_locked"),
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
