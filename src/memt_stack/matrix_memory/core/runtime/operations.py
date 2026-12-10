# 计算入口与元数据准入：map/reduce/update 委托及预算预留。

from __future__ import annotations


class OperationMixin:
    """Runtime 的计算调用入口与元数据预算检查。"""

    def map(self, operation, *sources, destination=None, output_descriptor=None,
            execution="auto", tile_shape=None):
        """Apply an operation with bounded resources and one atomic publication."""
        from ..managed import execute_map

        with self._execution_lock:
            return execute_map(self, operation, sources, destination, output_descriptor, execution, tile_shape)

    def reduce(self, source, reducer=None):
        from ..managed import execute_reduce

        with self._execution_lock:
            return execute_reduce(self, source, reducer)

    def execute_update(self, handle, operator, *, sources=(), options=None,
                       successor_regions=None, stream=None):
        """Execute an independent-page adapter update and publish on success.

        The destination base is input zero. Additional managed handles are
        captured atomically with that base. The Runtime owns the ordinary
        transaction and its snapshots; no automatic retry is performed.
        """
        from ...planning.update.update_runtime import execute_update
        return execute_update(
            self, handle, operator, sources=sources, options=options,
            successor_regions=successor_regions, stream=stream,
        )

    def retry_update_cleanup(self):
        """Retry resource cleanup only; never replay an update or commit."""
        errors = []
        with self._execution_lock:
            for key, owner in tuple(self._pending_update_cleanup.items()):
                try:
                    owner.close()
                except Exception as exc:
                    errors.append(f"{key}: {type(exc).__name__}: {exc}")
                else:
                    with self._metadata_lock:
                        del self._pending_update_cleanup[key]
        return tuple(errors)

    @property
    def pending_update_cleanup_count(self):
        with self._execution_lock:
            return len(self._pending_update_cleanup)

    def _metadata_entry_count(self) -> int:
        """Count registered metadata identities and unique physical map nodes."""
        return (
            self.page_version_store.count()
            + self.manifest_store.manifest_count()
            + self.manifest_store.segment_count()
            + self.manifest_store.page_map_node_count()
            + self.object_store.count()
            + self._planning_metadata_entries
            + (self.device_residency._candidate_metadata_count
               if self.device_residency is not None else 0)
        )

    def _try_reserve_planning_entries(self, count):
        """Reserve transient planner identities without triggering GC."""
        if type(count) is not int or count < 0:
            raise ValueError("invalid planning metadata count")
        with self._metadata_lock:
            self._ensure_open()
            if (self.budget is not None
                    and self._metadata_entry_count() + count > self.budget.cached_metadata_entries):
                return False
            self._planning_metadata_entries += count
            return True

    def _release_planning_entries(self, count):
        with self._metadata_lock:
            if type(count) is not int or not 0 <= count <= self._planning_metadata_entries:
                raise RuntimeError("planning metadata reservation mismatch")
            self._planning_metadata_entries -= count

    def _check_metadata_room(self, requested):
        if self.budget is not None:
            from ...errors import ResourceBudgetExceeded

            def fits():
                # Physical map nodes and PageVersion records are distinct.
                return (
                    self._metadata_entry_count() + requested
                    <= self.budget.cached_metadata_entries
                )

            with self._metadata_lock:
                if not fits():
                    self.collect_garbage()
                    if not fits():
                        raise ResourceBudgetExceeded("matrix Page metadata exceeds the runtime entry budget")

    def _check_storage_room(self, requested):
        if self.budget is not None and self.disk_store.used_bytes + self.disk_store.reserved_payload_bytes + requested > self.budget.storage_bytes:
            from ...errors import ResourceBudgetExceeded

            self.collect_garbage()
            if self.disk_store.used_bytes + self.disk_store.reserved_payload_bytes + requested > self.budget.storage_bytes:
                raise ResourceBudgetExceeded("candidate data exceeds available runtime storage budget")
