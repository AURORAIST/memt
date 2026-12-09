"""Counter boundaries shared by every execution mode."""
from dataclasses import asdict

COUNTERS = ("upload_count", "upload_bytes", "readback_count", "readback_bytes",
            "eviction_count", "cache_hit_count", "cache_miss_count")


def counter_delta(before, after):
    result = {key: getattr(after, key) - getattr(before, key) for key in COUNTERS}
    if any(value < 0 for value in result.values()):
        raise RuntimeError("non-monotonic residency counters")
    return result


def resource_report(runtime):
    return {"pool": asdict(runtime.device_pool.stats()),
            "residency": asdict(runtime.device_residency.stats())}


def check_clean(resources):
    pool, residency = resources["pool"], resources["residency"]
    if (pool["active_leases"] or pool["deferred_release_allocations"]
            or residency["active_page_leases"] or residency["pending_page_leases"]
            or pool["allocated_bytes"] != residency["resident_bytes"]
            or pool["peak_allocated_bytes"] > pool["capacity_bytes"]):
        raise RuntimeError("device resource cleanup/accounting failed")
