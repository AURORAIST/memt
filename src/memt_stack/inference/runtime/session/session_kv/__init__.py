# 把流式会话的原生 KV 行换出到主机文件并在重新创建时恢复。

"""Swap a streaming session's native KV rows out to host storage and back.

A memory snapshot carries MemT's latent state only, so without this module an
eviction would drop the session's KV cache and the next turn would re-prefill
the whole conversation. The committed prefix is captured before ``close_kv``:
freeing a session returns its KV indices to the allocator, and the next
allocation can write into them immediately, so the device-to-host copy is the
last moment the rows still belong to this session.

Storage is one file per rank (``kv/rank-<r>/<session>.kv``). Ranks own different
KV shards, so they cannot share a file, and the name deliberately does not end
in ``.safetensors`` so snapshot listing never reports KV as memory.
"""

from memt_stack.inference.runtime.session.session_kv.cache import capture
from memt_stack.inference.runtime.session.session_kv.state import (
    dropped,
    forget_dropped,
    kv_path,
)
from memt_stack.inference.runtime.session.session_kv.transfer import (
    discard,
    restore,
    swap_out,
)

__all__ = [
    "capture",
    "discard",
    "dropped",
    "forget_dropped",
    "kv_path",
    "restore",
    "swap_out",
]
