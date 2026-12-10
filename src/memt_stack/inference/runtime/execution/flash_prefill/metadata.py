# 元数据地址修复与暂存观测：保持捕获张量地址稳定并估算 C4 logits 空间。

"""Captured metadata address repair and scratch observation."""

CORE_STABLE_FIELDS = (
    "raw_out_loc",
    "seq_lens_casual",
    "positions_casual",
    "c4_out_loc",
    "c128_out_loc",
    "c4_topk_lengths_raw",
    "c4_topk_lengths_clamp1",
    "c4_sparse_topk_lengths",
    "c4_sparse_page_indices",
    "c4_sparse_raw_indices",
)


def _tensor_addresses(value, path, seen):
    """Host-only shape/address inspection; never read GPU tensor contents."""
    if value is None or id(value) in seen:
        return ()
    seen.add(id(value))
    if callable(getattr(value, "data_ptr", None)):
        return ((path, value.data_ptr(), tuple(value.shape), str(value.dtype)),)
    if isinstance(value, (tuple, list)):
        items = enumerate(value)
    elif isinstance(value, dict):
        items = value.items()
    else:
        items = vars(value).items() if hasattr(value, "__dict__") else ()
    return tuple(
        entry
        for key, child in items
        for entry in _tensor_addresses(child, f"{path}.{key}", seen)
    )


def metadata_addresses(metadata):
    core = metadata.core_attn_metadata
    values = {f"core.{name}": getattr(core, name) for name in CORE_STABLE_FIELDS}
    values.update(
        indexer=metadata.indexer_metadata, c4_compress=metadata.c4_compress_metadata
    )
    # Online c128 planner is intentionally replaceable in native replay. Its
    # pointers are not falsely classified as captured static tensors here.
    return tuple(
        entry
        for name, value in values.items()
        for entry in _tensor_addresses(value, name, set())
    )


def refresh_metadata(metadata, native_refresh):
    """Fix native core/indexer page-table alias after its in-place refresh.

    native DSV4AttnMetadata replaces core.page_table (237-276) while
    PagedIndexerMetadata.copy_ preserves indexer.page_table (173-188).
    Captured indexer kernels retain the latter address. Rebind the eager core
    view to it; do not reallocate the indexer's captured input.
    """
    before = metadata_addresses(metadata)
    result = native_refresh()
    if metadata_addresses(metadata) != before:
        raise RuntimeError("Flash replay changed a captured metadata address/shape")
    metadata.core_attn_metadata.page_table = metadata.indexer_metadata.page_table
    return result


def scratch_observation(tokens, *, context_capacity, free_bytes):
    """One FP32 C4 logits tensor, NOT total model/capture-pool peak usage."""
    compressed_columns = ((context_capacity + 255) // 256) * 64
    single_logits = tokens * compressed_columns * 4
    if free_bytes <= single_logits:
        raise ValueError("Insufficient free memory even for one C4 logits scratch")
    return {
        "single_c4_logits_bytes": single_logits,
        "free_bytes": free_bytes,
        "context_capacity": context_capacity,
        "total_capture_pool_bytes": None,
    }
