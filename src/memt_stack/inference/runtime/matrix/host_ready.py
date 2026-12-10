"""U4.1 bounded ready-sample selection using exact pinned Host PageVersions.

No HBM residency is assumed: the coordinated provider retires its entire
window after each Grant. This cost predicts SSD-to-Host payload demand only,
not physical SSD I/O, H2D savings, or latency. Reads still validate versions.
"""
from memt_stack.matrix_memory.planning.batch.vabp import choose_ready


def missing_host_bytes(reader, layer):
    step = reader.step
    step._ensure_active()
    backend = step.pool
    runtime = backend.runtime
    handle = backend._slot(reader.object_id).handle
    cache = runtime.page_store.cache
    missing = 0
    for mid in backend.groups[layer]:
        head = backend._heads[mid]
        coordinate = (head.start // (head.rows * head.columns),)
        # Use the actual pinned manifest, not the latest object version or a
        # mutable session-to-page hint. Never acquire metadata under cache lock.
        with runtime._metadata_lock:
            version = handle._resolve_page_version(coordinate, reader.snapshot)
            version_id = version.page_version_id
        if not cache.contains_valid(version_id):
            missing += head.rows * head.columns * 4
    return missing


def choose_host_ready(samples, layer, batch, bindings):
    """All candidates belong to the current layer barrier.

    Ties preserve the caller's U3 rotation. The caller removes the chosen
    sample and invokes this again after its actual execution; residency may
    have changed. No sample can starve inside a finite layer.
    """
    def cost(index):
        rid = samples[index].request.rid
        child = batch.child(rid)
        source = bindings[rid].slot_id
        return missing_host_bytes(child._readers[source], layer)

    return choose_ready(range(len(samples)), cost=cost, tie_break=lambda i: i)
