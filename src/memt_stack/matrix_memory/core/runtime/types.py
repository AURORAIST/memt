# Runtime 对外暴露的统计与垃圾回收报告。

from __future__ import annotations

from dataclasses import dataclass

from ...device.residency import DeviceResidencyStats


@dataclass(frozen=True)
class RuntimeStats:
    object_count: int
    manifest_count: int
    page_version_count: int
    replica_count: int
    valid_replica_count: int
    host_bytes: int
    active_snapshot_count: int
    working_set_limit_bytes: int | None
    host_peak_bytes: int
    disk_bytes: int
    disk_replica_count: int
    cache_hit_count: int
    cache_miss_count: int
    eviction_count: int
    resident_page_count: int
    cache_recovery_count: int
    active_page_lease_count: int
    pending_page_version_count: int
    retiring_page_version_count: int
    gc_run_count: int
    gc_total_reclaimed_page_versions: int
    checksum_verified_count: int = 0
    checksum_skipped_count: int = 0
    verified_cache_entries: int = 0
    device_residency: DeviceResidencyStats | None = None
    storage_mode: str = "temporary"
    journal_bytes: int = 0
    recovery_discarded_records: int = 0
    packs_compacted: int = 0
    compaction_skipped_count: int = 0
    compaction_bytes_reclaimed: int = 0


@dataclass(frozen=True)
class GCReport:
    active_root_manifests: int
    manifests_removed: int
    segments_removed: int
    page_versions_reclaimed: int
    page_versions_deferred: int
    pending_page_versions: int
    packs_compacted: int = 0
    compaction_bytes_reclaimed: int = 0
    compaction_skipped: int = 0
