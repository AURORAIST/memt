# 快照后端选择与每 rank 存储缓存。

"""Snapshot backend selection and per-rank store cache."""

from pathlib import Path

from memt_stack.snapshot_store import SnapshotCorrupt, TensorSnapshotStore

BACKEND_FILE = "file"
BACKEND_MATRIX_MEMORY = "memt_stack.matrix_memory"
_BACKENDS = {None, BACKEND_FILE, "safetensors", BACKEND_MATRIX_MEMORY}

# One open store per (root, identity); tests clear and close this explicitly.
_STORES: dict[tuple[str, str], TensorSnapshotStore] = {}


def _check_backend(backend):
    if backend not in _BACKENDS:
        raise ValueError(f"unknown snapshot backend: {backend!r}")
    return backend


def _store_root(directory: Path | str, backend: str, rank: int) -> Path:
    return Path(directory) / backend / f"rank-{int(rank)}"


def _store_for(directory, identity, rank, *, create: bool):
    root = _store_root(directory, BACKEND_MATRIX_MEMORY, rank)
    cache_key = (str(root), identity)
    cached = _STORES.get(cache_key)
    if cached is not None:
        return cached
    if not create and not (root / "index.json").is_file():
        return None
    try:
        store = TensorSnapshotStore(root, metadata={"identity": identity}, device="cpu")
    except SnapshotCorrupt as error:
        raise ValueError("Snapshot model/encoding/format identity mismatch") from error
    _STORES[cache_key] = store
    return store
