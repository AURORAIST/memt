# 指标快照：活动 gauge、累计 counter 与协调/租户调度状态。

"""Runtime metrics snapshot."""


class MetricsMixin:
    def _maybe_sample_matrix_resources(self):
        """Throttled U5 sampling, also covering pure-query runs between scrapes."""
        runtime = getattr(getattr(self, "_matrix_bridge", None), "runtime", None)
        sampler = getattr(runtime, "maybe_sample_resource_usage", None)
        if sampler is not None:
            try:
                sampler()
            except Exception:
                # 观测失败不影响指标端点。
                pass

    def metrics_snapshot(self):
        """Live gauges plus accumulated counters served by the metrics endpoint."""
        self._maybe_sample_matrix_resources()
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
                        "memt_u4_adopted_candidates_total": device_stats.adopted_candidate_count,
                        "memt_u4_reclaimed_candidates_total": device_stats.reclaimed_candidate_count,
                    }
                )
                # candidate_lifetime：候选保留到采纳/回收的平均时长。
                lifetime_total = (
                    device_stats.adopted_candidate_lifetime_ns
                    + device_stats.reclaimed_candidate_lifetime_ns
                )
                lifetime_count = (
                    device_stats.adopted_candidate_count
                    + device_stats.reclaimed_candidate_count
                )
                if lifetime_count and lifetime_total:
                    gauges["memt_u4_candidate_lifetime_samples_total"] = lifetime_count
                    gauges["memt_u4_candidate_mean_lifetime_ms"] = (
                        lifetime_total / lifetime_count / 1_000_000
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
            # U6：deferred 只让出一轮选择，不计服务量子；按租户暴露便于定位饿死。
            for tenant, count in ready_state["deferred"].items():
                snapshot["gauges"][f'memt_ready_deferred_total{{tenant="{tenant}"}}'] = count
            snapshot["gauges"]["memt_ready_deferred_total"] = ready_state["deferred_total"]
            snapshot["gauges"]["memt_ready_normalized_service_gap"] = ready_state[
                "normalized_service_gap"
            ]
            # 规格指标名的兼容别名，与 memt_ready_* 同源。
            snapshot["gauges"]["memt_fair_peak_competing_tenants"] = ready_state[
                "peak_competing_tenants"
            ]
        matrix_runtime = getattr(getattr(self, "_matrix_bridge", None), "runtime", None)
        if matrix_runtime is not None:
            # 账本写失败只累加计数；暴露出来避免“观测静默丢失”。
            ledger_errors = getattr(matrix_runtime, "resource_ledger_errors", 0)
            pool = getattr(matrix_runtime, "device_pool", None)
            snapshot["gauges"]["memt_resource_ledger_errors"] = (
                ledger_errors + getattr(pool, "resource_ledger_errors", 0)
            )
        ledger = getattr(matrix_runtime, "resource_ledger", None)
        if ledger is not None:
            try:
                summary = ledger.summary()
            except Exception:
                # 观测失败不得影响指标端点。
                summary = None
            if summary is not None:
                snapshot["resource_events"] = summary
                counts = summary["counts_by_event_type"]
                by_type = summary["bytes_by_event_type"]
                occupied = summary["occupancy_byte_ns"]
                snapshot["gauges"].update({
                    "memt_resource_current_bytes": sum(
                        summary["current_bytes_by_tier"].values()
                    ),
                    "memt_resource_occupied_byte_ns": sum(occupied.values()),
                    "memt_resource_h2d_bytes": by_type.get("h2d", 0),
                    "memt_resource_d2h_bytes": by_type.get("d2h", 0),
                    "memt_resource_commit_events": counts.get("commit", 0),
                    "memt_resource_abort_events": counts.get("abort", 0),
                    # U5 调度归因：native_group_report 是唯一来源，
                    # 指标与资源成本报告共用同一 summary 计算。
                    "memt_resource_scheduler_seconds_total": (
                        summary["native_group"]["scheduler_seconds"]
                    ),
                    "memt_resource_estimated_transfer_bytes_total": (
                        summary["native_group"]["estimated_transfer_bytes"]
                    ),
                    "memt_resource_actual_transfer_bytes_total": (
                        summary["native_group"]["actual_transfer_bytes"]
                    ),
                    "memt_resource_native_group_layers_total": (
                        summary["native_group"]["reports"]
                    ),
                    "memt_resource_native_group_lanes_total": (
                        summary["native_group"]["lanes"]
                    ),
                    "memt_resource_native_group_fallbacks_total": (
                        summary["native_group"]["fallbacks"]
                    ),
                    "memt_u4_resident_hit_rate": (
                        summary["native_group"]["resident_hit_rate"] or 0.0
                    ),
                    # 旧指标名保留兼容，但统一由 observability 账本派生，
                    # 避免与 MatrixLedger 形成两个搬运/占用口径。
                    "memt_ledger_h2d_bytes": by_type.get("h2d", 0),
                    "memt_ledger_d2h_bytes": by_type.get("d2h", 0),
                    "memt_ledger_hbm_byte_seconds": occupied["hbm"] / 1_000_000_000,
                    "memt_ledger_physical_hbm_byte_seconds": (
                        occupied["hbm"] / 1_000_000_000
                    ),
                })
        return snapshot
