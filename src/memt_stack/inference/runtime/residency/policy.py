"""Deterministic LRU ordering over states already proven safe to evict."""


def lru_candidates(records, *, protected, pinned, last_access):
    eligible = (
        record
        for record in records
        if record.handle not in protected
        and record.gpu_slot is not None
        and record.pending is None
        and not record.poisoned
        and not record.destination
        and not pinned(record.handle)
    )
    return sorted(
        eligible,
        key=lambda record: (last_access.get(record.handle, 0), record.handle.state_id),
    )
