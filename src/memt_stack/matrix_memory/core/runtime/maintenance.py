# 运行时观测与垃圾回收：统计、指标、backing 账目与 PageVersion 回收。

from __future__ import annotations

from ...errors import PageVersionNotFound
from .types import GCReport, RuntimeStats


class MaintenanceMixin:
    """Runtime 的统计视图与 GC 流程。"""

    def stats(self) -> RuntimeStats:
        verified, skipped, cached_checksums = self.page_store.verification.stats()
        if self._durability is not None:
            storage_mode = "durable"
        elif self._storage_config is not None:
            storage_mode = "directory"
        else:
            storage_mode = "temporary"
        return RuntimeStats(
            object_count=self.object_store.count(),
            manifest_count=self.manifest_store.manifest_count(),
            page_version_count=self.page_version_store.count(),
            replica_count=len(self.host_store.catalog.all()),
            valid_replica_count=self.host_store.catalog.count_valid(),
            host_bytes=self.host_store.used_bytes,
            active_snapshot_count=self.snapshot_manager.active_count,
            working_set_limit_bytes=self.page_store.working_set_bytes,
            host_peak_bytes=self.page_store.cache.peak_bytes,
            disk_bytes=self.disk_store.used_bytes,
            disk_replica_count=len(self.disk_store.catalog.all()),
            cache_hit_count=self.page_store.cache.hit_count,
            cache_miss_count=self.page_store.cache.miss_count,
            eviction_count=self.page_store.cache.eviction_count,
            resident_page_count=self.page_store.cache.resident_page_count,
            cache_recovery_count=self.page_store.cache_recovery_count,
            active_page_lease_count=self.lifecycle.active_lease_count,
            pending_page_version_count=self.lifecycle.pending_page_count,
            retiring_page_version_count=self.lifecycle.retiring_page_count,
            gc_run_count=self._gc_run_count,
            gc_total_reclaimed_page_versions=self.lifecycle.total_reclaimed,
            checksum_verified_count=verified,
            checksum_skipped_count=skipped,
            verified_cache_entries=cached_checksums,
            device_residency=(
                self.device_residency.stats()
                if self.device_residency is not None else None
            ),
            storage_mode=storage_mode,
            journal_bytes=(
                self._durability.journal_bytes if self._durability is not None else 0
            ),
            recovery_discarded_records=(
                self._durability.discarded_records
                if self._durability is not None else 0
            ),
            packs_compacted=self.disk_store.packs_compacted,
            compaction_skipped_count=self.disk_store.compaction_skipped_count,
            compaction_bytes_reclaimed=self.disk_store.compaction_bytes_reclaimed,
        )

    def backing_accounting(self):
        """Observe the existing Host and SSD allocators at a control boundary.

        These are global managed bytes, not per-tenant quotas or process RSS.
        Host covers cached payload; transient pageable and pinned staging
        remain governed by their own execution limits. Call only from the
        owning worker; external mutations cannot be made atomic by this view.
        """
        with self._execution_lock, self._metadata_lock:
            self._ensure_open()
            cache = self.page_store.cache
            with cache._lock:
                host = self.host_store.used_bytes
                resident = cache.used_bytes
            return {
                "host": {
                    "used_bytes": host, "cached_bytes": resident,
                    "cache_capacity_bytes": cache.capacity_bytes,
                    "budget_bytes": self.budget.host_payload_bytes if self.budget is not None else None,
                    "pinned_budget_bytes": self.budget.pinned_bytes if self.budget is not None else None,
                },
                "ssd": self.disk_store.payload_accounting(),
                "tenants": None if self._backing_limits is None else {
                    "host": cache.tenant_usage(),
                    "ssd": self.disk_store.tenant_usage(),
                },
            }

    def metrics(self) -> dict:
        """Return a flat, JSON-serialisable view with stable key names."""
        stats = self.stats()
        values = {
            "runtime.objects": stats.object_count,
            "runtime.manifests": stats.manifest_count,
            "runtime.page_versions": stats.page_version_count,
            "runtime.disk_bytes": stats.disk_bytes,
            "runtime.host_bytes": stats.host_bytes,
            "runtime.snapshots_active": stats.active_snapshot_count,
            "runtime.page_leases_active": stats.active_page_lease_count,
            "runtime.checksum_verified": stats.checksum_verified_count,
            "runtime.checksum_skipped": stats.checksum_skipped_count,
            "gc.runs": stats.gc_run_count,
            "gc.reclaimed_page_versions": stats.gc_total_reclaimed_page_versions,
            "storage.mode": stats.storage_mode,
            "storage.journal_bytes": stats.journal_bytes,
            "storage.recovery_discarded_records": stats.recovery_discarded_records,
            "storage.packs_compacted": stats.packs_compacted,
            "storage.compaction_bytes_reclaimed": stats.compaction_bytes_reclaimed,
        }
        residency = stats.device_residency
        if residency is not None:
            values.update({
                "device.resident_bytes": residency.resident_bytes,
                "device.peak_resident_bytes": residency.peak_resident_bytes,
                "device.resident_pages": residency.resident_pages,
                "device.upload_bytes": residency.upload_bytes,
                "device.eviction_count": residency.eviction_count,
            })
        if self.device_pool is not None:
            pool = self.device_pool.stats()
            values.update({
                "device.allocated_bytes": pool.allocated_bytes,
                "device.peak_allocated_bytes": pool.peak_allocated_bytes,
                "device.free_bytes": pool.free_bytes,
                "device.active_leases": pool.active_leases,
                "device.tracked_events": pool.tracked_events,
            })
        return values

    def collect_garbage(self) -> GCReport:
        """Trace current roots and active Snapshots, then reclaim unreachable versions.

        Manifest.parent_manifest_id is historical metadata, not a strong data
        reference. Only current object roots and active Snapshot roots retain data.
        """
        self._ensure_open()
        with self._metadata_lock:
            object_roots = {
                record.published_manifest_id for record in self.object_store.all()
            }
            group_roots = {
                manifest_id
                for group in self.group_store.all()
                for manifest_id in group.members.values()
            }
            snapshot_roots = set(self.snapshot_manager.active_manifest_ids())
            roots = (
                object_roots | group_roots | snapshot_roots
                | set(self._unpublished_roots.values())
            )

            all_manifests = self.manifest_store.all_manifests()
            manifests_by_id = {item.manifest_id: item for item in all_manifests}
            missing_roots = roots - set(manifests_by_id)
            if missing_roots:
                raise RuntimeError(
                    f"GC found missing root Manifest(s): {sorted(missing_roots)}"
                )

            reachable_manifest_ids = set(roots)
            reachable_segment_ids = set()
            reachable_page_version_ids = set()
            for manifest_id in reachable_manifest_ids:
                manifest = manifests_by_id[manifest_id]
                segment = self.manifest_store.get_segment(
                    manifest.segment_version_id
                )
                reachable_segment_ids.add(segment.segment_version_id)
                for _, page_version_id in segment.page_map.iter_entries():
                    # Fail closed: a reachable manifest must never silently lose a Page.
                    self.page_version_store.get(page_version_id)
                    reachable_page_version_ids.add(page_version_id)

            pending_ids = set(self.lifecycle.pending_page_version_ids())
            retained_page_version_ids = reachable_page_version_ids | pending_ids

            manifests_removed = 0
            for manifest in all_manifests:
                if manifest.manifest_id not in reachable_manifest_ids:
                    self.manifest_store.delete_manifest(manifest.manifest_id)
                    manifests_removed += 1

            segments_removed = 0
            for segment in self.manifest_store.all_segments():
                if segment.segment_version_id not in reachable_segment_ids:
                    self.manifest_store.delete_segment(segment.segment_version_id)
                    segments_removed += 1

            page_versions_reclaimed = 0
            page_versions_deferred = 0
            candidates = []
            for page_version in self.page_version_store.all():
                page_version_id = page_version.page_version_id
                if page_version_id in retained_page_version_ids:
                    continue
                # A final-lease callback may finish concurrently after the
                # enumeration snapshot was taken. Do not resurrect its tombstone.
                try:
                    self.page_version_store.get(page_version_id)
                except PageVersionNotFound:
                    continue
                lifecycle_state = self.lifecycle.state(page_version_id)
                if lifecycle_state == "RECLAIMING":
                    continue
                if lifecycle_state == "UNREGISTERED":
                    # Recheck after observing UNREGISTERED: a concurrent final
                    # lease callback may have removed both metadata and record.
                    try:
                        self.page_version_store.get(page_version_id)
                    except PageVersionNotFound:
                        continue
                    self.lifecycle.register_page_version(page_version_id)
                candidates.append(page_version_id)

            # The journal must forget these PageVersions before their backing
            # data disappears, or a recovery would validate a deleted file.
            self._record_durable_drops(candidates)

            for page_version_id in candidates:
                def reclaim(version_id=page_version_id):
                    self.page_store.discard_page_version(version_id)
                    self.page_version_store.delete(version_id)

                if self.device_residency is not None:
                    # A device replica is a cache copy, not a logical root.
                    # Retire it before PageLifecycleManager can delete the
                    # authoritative PageVersion backing data. Active GPU leases
                    # keep a PageLease open until their CUDA Events complete.
                    self.device_residency.retire_page_version(page_version_id)

                status = self.lifecycle.retire_page_version(
                    page_version_id, reclaim
                )
                if status == "RECLAIMED":
                    page_versions_reclaimed += 1
                elif status == "DEFERRED":
                    page_versions_deferred += 1

            # Retry pages whose final lease may have closed since an earlier GC.
            self.lifecycle.retry_deferred_reclamation()
            compacted, compaction_bytes, compaction_skipped = self.disk_store.compact()
            self._gc_run_count += 1
            return GCReport(
                active_root_manifests=len(roots),
                manifests_removed=manifests_removed,
                segments_removed=segments_removed,
                page_versions_reclaimed=page_versions_reclaimed,
                page_versions_deferred=page_versions_deferred,
                pending_page_versions=len(pending_ids),
                packs_compacted=compacted,
                compaction_bytes_reclaimed=compaction_bytes,
                compaction_skipped=compaction_skipped,
            )
