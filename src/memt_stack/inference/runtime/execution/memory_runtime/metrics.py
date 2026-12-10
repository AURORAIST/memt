# 指标快照：活动 gauge、累计 counter 与协调/租户调度状态。

"""Runtime metrics snapshot."""


class MetricsMixin:
    def metrics_snapshot(self):
        """Live gauges plus accumulated counters served by the metrics endpoint."""
        migration = self.residency.migration
        registry = self.worker_sessions.states
        gauges = {
            "memt_sessions": len(self.worker_sessions.sessions),
            "memt_open_transactions": len(self.worker_sessions.transactions),
            "memt_active_requests": len(self.worker_sessions.requests),
            "memt_states": len(registry.records),
            "memt_retired_states": len(registry.reclaimer.retired),
            "memt_gpu_slots_total": self.pool.capacity,
            "memt_gpu_slots_free": self.pool.free_slots,
            "memt_pinned_slots": sum(
                len(lease.states) for lease in self.residency.pins.active
            ),
            "memt_pending_transfers": 0
            if migration is None
            else len(migration.pending),
        }
        if self.external_storage:
            gauges.pop("memt_gpu_slots_total")
            gauges.pop("memt_gpu_slots_free")
            gauges["memt_external_slots_total"] = self.pool.capacity
            gauges["memt_external_slots_free"] = self.pool.free_slots
            gauges["memt_gpu_state_allocated_bytes"] = 0
        elif self.pool.state_layout == "paged":
            gauges["memt_gpu_pages_total"] = sum(
                p.capacity for p in self.pool.page_pools.values()
            )
            gauges["memt_gpu_pages_free"] = sum(
                p.slots.free_slots for p in self.pool.page_pools.values()
            )
            gauges["memt_gpu_state_allocated_bytes"] = self.pool.nbytes
        if self.host_pool is not None:
            gauges["memt_host_slots_total"] = self.host_pool.capacity
            gauges["memt_host_slots_free"] = self.host_pool.free_slots
            gauges["memt_staging_bytes"] = self.host_pool.staging_nbytes
            gauges["memt_host_bytes_total"] = self.host_pool.nbytes
            gauges["memt_host_ssd_backed"] = int(
                self.host_pool.config.backing_path is not None
            )
        matrix_ledger_snapshot = None
        if self._matrix_bridge is not None and self._matrix_ledger is not None:
            pages = self._matrix_bridge.pages
            if pages.replicas is not None:
                gauges.update(
                    memt_matrix_host_bytes=pages.host_nbytes,
                    memt_matrix_gpu_window_bytes=pages.replicas.nbytes,
                    memt_matrix_pinned_staging_bytes=pages.replicas.staging_bytes,
                    memt_matrix_workspace_peak_bytes=getattr(
                        pages, "workspace_peak", 0
                    ),
                )
            matrix_ledger_snapshot = self._matrix_ledger.snapshot()
            totals = matrix_ledger_snapshot["totals"]
            gauges["memt_ledger_hbm_byte_seconds"] = totals["logical_hbm_byte_seconds"]
            gauges["memt_ledger_physical_hbm_byte_seconds"] = totals[
                "physical_hbm_byte_seconds"
            ]
            gauges["memt_ledger_peak_bytes"] = totals["peak_bytes"]
            gauges["memt_ledger_copied_bytes"] = totals["copied_bytes"]
            gauges["memt_ledger_generated_bytes"] = totals["generated_bytes"]
            gauges["memt_ledger_h2d_bytes"] = totals["h2d_bytes"]
            gauges["memt_ledger_d2h_bytes"] = totals["d2h_bytes"]
            gauges["memt_ledger_scratch_peak_bytes"] = totals["scratch_peak_bytes"]
            gauges["memt_ledger_manifest_nodes"] = totals["manifest_nodes"]
        snapshot = self.metrics.snapshot(gauges)
        if self.backing_coordinator is not None:
            c = self.backing_coordinator
            runtime = self._matrix_bridge.runtime
            # Report JSON-safe aggregate evidence rather than exposing internal
            # tuple-keyed holder identities or resource ticket objects.
            physical = c.physical.snapshot()
            service = c.snapshot()
            gauges = snapshot["gauges"]
            gauges.update({
                "memt_coordinated_hbm_allocated_bytes": runtime.device_pool.stats().allocated_bytes,
                "memt_coordinated_frozen": int(service["frozen"] or c.physical.frozen),
                "memt_coordinated_idle": int(service["state"] == "idle"),
                "memt_coordinated_prepared_writers": len(self._prepared_matrix_steps),
            })
            for tier, value in physical["backing_commitments"].items():
                gauges[f"memt_coordinated_{tier}_committed_bytes"] = value
            observed = runtime.backing_accounting()
            for tier in ("host", "ssd"):
                gauges[f"memt_coordinated_{tier}_actual_bytes"] = sum(
                    row["used_bytes"] + row.get("reserved_bytes", 0)
                    for row in observed["tenants"][tier].values()
                )
            for tenant, credits in service["service"].items():
                gauges[f'memt_coordinated_service_credits{{tenant="{tenant}"}}'] = credits
            if self.coordinated_native:
                device_stats = runtime.device_residency.stats()
                gauges.update(
                    {
                        "memt_coordinated_pinned_active_bytes": physical["pinned"],
                        "memt_coordinated_hbm_peak_bytes": runtime.device_pool.stats().peak_allocated_bytes,
                        "memt_u4_resident_bytes": device_stats.resident_bytes,
                        "memt_u4_resident_upload_bytes": device_stats.upload_bytes,
                        "memt_u4_adopted_candidate_bytes": device_stats.adopted_candidate_bytes,
                        "memt_u4_reclaimed_candidate_bytes": device_stats.reclaimed_candidate_bytes,
                    }
                )
            snapshot["coordinated_state"] = {
                "mode": (
                    "joint_native"
                    if self.coordinated_batch
                    else "serial_native"
                    if self.coordinated_native
                    else "backing_only"
                ),
                "state": service["state"],
                "frozen": service["frozen"],
                "optimizations": {
                    "host_vabp": self.coordinated_host_vabp,
                    "resident_query": self.coordinated_resident_query,
                    "head_vabp": self.coordinated_head_vabp,
                    "pipeline_depth": self.coordinated_pipeline_depth,
                    "cot": self.coordinated_cot,
                    "pinned_budget_bytes": runtime.budget.pinned_bytes,
                },
                "service": service["service"], "raw_work": service["raw"],
                "pools": physical["pools"],
                "backing_commitments": physical["backing_commitments"],
                "actual": observed,
                "hbm_allocated_bytes": runtime.device_pool.stats().allocated_bytes,
            }
        if matrix_ledger_snapshot is not None:
            snapshot["matrix_ledger"] = matrix_ledger_snapshot
        ready_scheduler = getattr(self, "_tenant_ready_scheduler", None)
        if ready_scheduler is not None:
            ready_state = ready_scheduler.snapshot()
            snapshot["tenant_ready_scheduler"] = ready_state
            snapshot["gauges"]["memt_ready_peak_waiting_tenants"] = ready_state["peak_waiting_tenants"]
            snapshot["gauges"]["memt_ready_peak_competing_tenants"] = ready_state["peak_competing_tenants"]
            snapshot["gauges"]["memt_ready_peak_waiting_requests"] = ready_state["peak_waiting_requests"]
        matrix_runtime = getattr(getattr(self, "_matrix_bridge", None), "runtime", None)
        telemetry = getattr(matrix_runtime, "telemetry", None)
        if telemetry is not None:
            events = telemetry.snapshot()
            snapshot["resource_events"] = events
            totals = events["totals"]
            snapshot["gauges"].update({
                "memt_telemetry_allocated_bytes": totals["allocated_bytes"],
                "memt_telemetry_freed_bytes": totals["freed_bytes"],
                "memt_telemetry_current_bytes": totals["current_bytes"],
                "memt_telemetry_occupied_byte_ns": totals["occupied_byte_ns"],
                "memt_telemetry_h2d_bytes": events["tiers"]["hbm"]["transferred_in_bytes"],
                "memt_telemetry_d2h_bytes": events["tiers"]["hbm"]["transferred_out_bytes"],
                "memt_telemetry_commit_events": totals["commit_events"],
                "memt_telemetry_abort_events": totals["abort_events"],
            })
        return snapshot
