# Runtime 的构造、设备池挂载与关闭流程。

from __future__ import annotations

import os
from pathlib import Path
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

from ...device.residency import PageResidencyManager
from ...errors import RuntimeClosed, RuntimeCloseError
from ...storage.metadata_store import (
    GroupStore,
    ManifestStore,
    ObjectStore,
    PageVersionStore,
)
from ...storage.storage import DiskStore, HostStore, PageStore
from ..lifecycle import PageLifecycleManager
from ..snapshot import SnapshotManager


class RuntimeBase:
    """Runtime 的打开、资源装配与关闭。"""

    DEFAULT_WORKING_SET_BYTES = 64 * 1024 * 1024

    @property
    def page_graph_arena(self):
        """Lazily created per-lane CUDA Graph arena for page kernels.

        Constructed on first use so the default eager runtime never imports
        the graph code path. Graphs only replace per-page CPU submit; a
        capture failure always falls back to the eager launch.
        """
        arena = self.__dict__.get("_page_graph_arena")
        if arena is None:
            from ...planning.batch.page_graph_arena import PageGraphArena

            arena = PageGraphArena(self)
            self.__dict__["_page_graph_arena"] = arena
        return arena

    @classmethod
    def open(cls, *, device="auto", budget=None, storage=None, resource_ledger=None,
             ledger_path=None):
        """Open the managed, in-process runtime with an automatically owned pool.

        ``storage`` is ``None`` (temporary directory), a ``Path`` (durable
        directory) or a ``StorageConfig``. An explicit ``resource_ledger``
        with ``ledger_path`` is appended to that JSONL file on close, mirroring
        the ``MEMT_RESOURCE_LEDGER`` environment path owned by DevicePool.
        """
        from ...device.pool import BytearrayDeviceBackend, DevicePool
        from ..budget import ResourceBudget

        budget = ResourceBudget() if budget is None else budget
        if not isinstance(budget, ResourceBudget):
            raise TypeError("budget must be a ResourceBudget")
        if device == "auto":
            try:
                import torch
            except ImportError:
                device = "cpu"
            else:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if not isinstance(device, str) or (device != "cpu" and not device.startswith("cuda")):
            raise ValueError("device must be 'auto', 'cpu', or a CUDA device")
        backend = BytearrayDeviceBackend() if device == "cpu" else None
        pool = DevicePool(budget.device_bytes, backend=backend, device=device,
                          alignment=1 if backend is not None else 256)
        pageable = budget.host_payload_bytes - budget.pinned_bytes
        try:
            return cls(
                pageable // 2, device_pool=pool, owns_device_pool=True,
                budget=budget, storage=storage, resource_ledger=resource_ledger,
                ledger_path=ledger_path,
            )
        except BaseException:
            pool.close(wait=True)
            raise

    def __init__(
        self,
        working_set_bytes: int | None = DEFAULT_WORKING_SET_BYTES,
        *,
        device_pool=None,
        device_cache_bytes: int | None = None,
        owns_device_pool: bool = False,
        budget=None,
        storage=None,
        resource_ledger=None,
        ledger_path=None,
    ):
        if working_set_bytes is not None:
            if not isinstance(working_set_bytes, int) or isinstance(working_set_bytes, bool):
                raise ValueError("working_set_bytes must be a non-negative integer or None")
            if working_set_bytes < 0:
                raise ValueError("working_set_bytes must be non-negative")
        self.runtime_id = f"runtime-{uuid4().hex}"
        if resource_ledger is not None and not callable(getattr(resource_ledger, "record", None)):
            raise TypeError("resource_ledger must provide record(event_type, **fields)")
        self.resource_ledger = resource_ledger
        self.resource_ledger_errors = 0
        if ledger_path is not None and not isinstance(ledger_path, (str, Path)):
            raise TypeError("ledger_path must be a path string, Path, or None")
        self._resource_ledger_path = None if ledger_path is None else Path(ledger_path)
        if self._resource_ledger_path is not None and resource_ledger is None:
            raise ValueError("ledger_path requires an explicit resource_ledger")
        # 周期采样的最小间隔；0 表示只在显式边界采样。
        self._resource_sample_interval_ns = 1_000_000 * int(
            os.environ.get("MEMT_RESOURCE_SAMPLE_INTERVAL_MS", "1000") or 0
        )
        self._last_resource_sample_ns = 0
        # Experimental version-continuous residency remains opt-in until CUDA
        # validation and the full producer pipeline have passed.
        self.retain_backed_outputs = False
        self.budget = budget
        self._host_window = (
            budget.host_payload_bytes - budget.pinned_bytes - working_set_bytes
            if budget is not None else None
        )
        self._execution_lock = RLock()
        self._compute_scope = None
        self._unpublished_roots = {}
        self._backing_tenants = {}
        self._backing_limits = None
        self.object_store = ObjectStore()
        self.manifest_store = ManifestStore()
        self.page_version_store = PageVersionStore()
        self.group_store = GroupStore()
        self.lifecycle = PageLifecycleManager()
        self.host_store = HostStore(resource_ledger=resource_ledger)
        self._durability = None
        self._durability_error = None
        self._storage_config = None
        self.recovery_report = None
        pages_directory = None
        packs_directory = None
        durable = False
        if storage is not None:
            from ...storage.durability import DurabilityManager, StorageConfig

            if isinstance(storage, StorageConfig):
                config = storage
            else:
                config = StorageConfig(directory=Path(storage), durable=True)
            if not isinstance(config, StorageConfig):
                raise TypeError("storage must be a Path, a StorageConfig, or None")
            if config.directory is None:
                raise ValueError("storage requires a directory")
            self._storage_config = config
            if config.durable:
                self._durability = DurabilityManager(config)
                pages_directory = self._durability.root / "pages"
                packs_directory = self._durability.root / "packs"
                durable = True
        try:
            self.disk_store = DiskStore(
                None if (durable or self._storage_config is None)
                else self._storage_config.directory,
                capacity_bytes=None if budget is None else budget.storage_bytes,
                pages_directory=pages_directory,
                packs_directory=packs_directory,
                durable=durable,
                resource_ledger=resource_ledger,
            )
        except BaseException:
            if self._durability is not None:
                self._durability.close()
            raise
        if self._durability is not None:
            # Pack compaction must journal the new locations before it removes
            # the source pack, otherwise recovery can reference a deleted file.
            self.disk_store.extent_recorder = self._record_durable_relocations
        self.page_store = PageStore(
            self.host_store,
            self.disk_store,
            working_set_bytes,
            pin_checker=self.lifecycle.is_pinned,
            begin_eviction=self.lifecycle.begin_eviction,
            end_eviction=self.lifecycle.end_eviction,
            verification_capacity=(
                min(budget.cached_metadata_entries, 65_536)
                if budget is not None else 4096
            ),
            resource_ledger=resource_ledger,
        )
        self.snapshot_manager = SnapshotManager(self.runtime_id)
        self._metadata_lock = RLock()
        self._planning_metadata_entries = 0
        self._pending_update_cleanup = {}
        self._scan_directions: dict = {}
        self._closed = False
        self._gc_run_count = 0
        self.device_pool = None
        self.device_residency: PageResidencyManager | None = None
        self._owns_device_pool = False
        if self._durability is not None:
            try:
                self._restore_from_storage()
            except BaseException:
                self.page_store.close()
                self._durability.close()
                raise
        if device_pool is not None:
            try:
                self.attach_device_pool(
                    device_pool,
                    capacity_bytes=device_cache_bytes,
                    owns_pool=owns_device_pool,
                )
            except Exception:
                # Constructor failure must not leak the temporary DiskStore.
                self.page_store.close()
                if self._durability is not None:
                    self._durability.close()
                raise
        elif device_cache_bytes is not None or owns_device_pool:
            raise ValueError(
                "device_cache_bytes/owns_device_pool require a device_pool"
            )

    def attach_device_pool(
        self, pool, *, capacity_bytes: int | None = None, owns_pool: bool = False
    ) -> PageResidencyManager:
        """Attach a fixed DevicePool and enable PageVersion device residency.

        The Runtime does not own an externally supplied pool unless owns_pool=True.
        """
        with self._metadata_lock:
            self._ensure_open()
            if self.device_residency is not None:
                raise RuntimeError("a DevicePool is already attached to this Runtime")
            manager = PageResidencyManager(self, pool, capacity_bytes=capacity_bytes)
            if self.resource_ledger is not None:
                pool.set_resource_ledger(self.resource_ledger)
            self.device_pool = pool
            self.device_residency = manager
            self._owns_device_pool = bool(owns_pool)
            # 未显式传入账本时采用设备池按环境附加的账本，确保 kernel
            # 事件与 allocate/h2d/d2h 落到同一份事件流。
            if self.resource_ledger is None:
                self.resource_ledger = getattr(pool, "resource_ledger", None)
            if self.resource_ledger is not None:
                # 环境附加账本同样需要一个初始占用锚点。
                self.sample_resource_usage()
            return manager

    def attach_resource_ledger(self, ledger):
        """Attach an observational event ledger without changing runtime policy."""
        if ledger is None or not callable(getattr(ledger, "record", None)):
            raise TypeError("ledger must provide record(event_type, **fields)")
        with self._metadata_lock:
            self._ensure_open()
            if self.resource_ledger is not None and self.resource_ledger is not ledger:
                raise ValueError("a different resource ledger is already attached")
            self.resource_ledger = ledger
            self.host_store.set_resource_ledger(ledger)
            self.page_store.set_resource_ledger(ledger)
            self.disk_store.set_resource_ledger(ledger)
            if self.device_pool is not None:
                self.device_pool.set_resource_ledger(ledger)
            self.sample_resource_usage()
        return ledger

    def _record_resource_event(self, event_type, **fields):
        """Emit best-effort observability; ledger failures never alter runtime semantics."""
        ledger = self.resource_ledger
        if ledger is None:
            return
        try:
            ledger.record(event_type, **fields)
        except Exception:
            self.resource_ledger_errors += 1

    def sample_resource_usage(self) -> dict:
        """Sample managed HBM, Host, and SSD occupancy at one control boundary.

        HBM allocation lifetimes are also tracked exactly by DevicePool events.
        Host and SSD snapshots are exact at sampling instants; Byte-Second
        integration between samples is a last-observation-hold estimate. SSD
        pack extents share physical files, so samples measure physical occupancy
        without summing each Page payload as a separate allocation.
        """
        with self._execution_lock, self._metadata_lock:
            self._ensure_open()
            sampled_ns = monotonic_ns()
            self._last_resource_sample_ns = sampled_ns
            host_bytes = int(self.host_store.used_bytes)
            ssd_bytes = int(self.disk_store.payload_accounting()["used_bytes"])
            hbm_bytes = (
                int(self.device_pool.stats().allocated_bytes)
                if self.device_pool is not None else 0
            )
            values = {"hbm": hbm_bytes, "host": host_bytes, "ssd": ssd_bytes}
            for tier, byte_count in values.items():
                self._record_resource_event(
                    "sample",
                    resource_tier=tier,
                    bytes=byte_count,
                    start_ns=sampled_ns,
                    end_ns=sampled_ns,
                    metadata={
                        "source": "Runtime.sample_resource_usage",
                        "measurement": "managed_pool_snapshot",
                        "exact_at_sample": True,
                        "integration": "last_observation_hold",
                    },
                )
            return {
                "sampled_at_ns": sampled_ns,
                **{f"{tier}_bytes": value for tier, value in values.items()},
            }

    def maybe_sample_resource_usage(self, *, force=False) -> dict | None:
        """Throttled periodic sample for long, query-only runs.

        Commit/rollback already sample at transaction boundaries. Pure query
        workloads never cross those boundaries, so forward completion and the
        metrics endpoint call this instead. Failures stay observational and
        never affect execution.
        """
        if self.resource_ledger is None or self._closed:
            return None
        now = monotonic_ns()
        if (
            not force
            and self._resource_sample_interval_ns > 0
            and now - self._last_resource_sample_ns < self._resource_sample_interval_ns
        ):
            return None
        try:
            return self.sample_resource_usage()
        except Exception:
            # 采样只是观测；关闭竞态或存储异常都不得中断请求路径。
            return None

    def _flush_resource_ledger(self) -> None:
        path = self._resource_ledger_path
        ledger = self.resource_ledger
        if path is None or ledger is None:
            return
        try:
            ledger.write_jsonl(path, append=True)
        except Exception:
            self.resource_ledger_errors += 1

    def _ensure_open(self):
        if self._closed:
            raise RuntimeClosed("Runtime is closed")

    def _next_scan_reverse(self, key) -> bool:
        """Return the scan direction for a repeated pass over the same sources."""
        with self._metadata_lock:
            reverse = self._scan_directions.pop(key, False)
            self._scan_directions[key] = not reverse
            if len(self._scan_directions) > 32:
                self._scan_directions.pop(next(iter(self._scan_directions)))
            return reverse

    def close(self, *, wait: bool = False):
        with self._metadata_lock:
            if self._closed:
                return
            if self.device_residency is not None:
                # Reap already-closed DeviceLeases before checking PageLease
                # counts. With wait=True this waits for their Events; open user
                # leases remain explicit ownership and are never auto-closed.
                self.device_residency.reap(wait=wait)
            blockers = []
            if self._pending_update_cleanup:
                blockers.append("managed update cleanup pending; call retry_update_cleanup()")
            if self._compute_scope is not None:
                blockers.append("active managed compute scope")
            if self._planning_metadata_entries:
                blockers.append("active metadata reservation(s)")
            if self.snapshot_manager.active_count:
                blockers.append(f"{self.snapshot_manager.active_count} active Snapshot(s)")
            if self._unpublished_roots:
                blockers.append(f"{len(self._unpublished_roots)} unfinished matrix creation(s)")
            if self.lifecycle.active_lease_count:
                blockers.append(f"{self.lifecycle.active_lease_count} active PageLease(s)")
            if self.lifecycle.pending_page_count:
                blockers.append(f"{self.lifecycle.pending_page_count} pending PageVersion(s)")
            if self.lifecycle.retiring_page_count:
                blockers.append(f"{self.lifecycle.retiring_page_count} retiring PageVersion(s)")
            if blockers:
                # Do not partially close: the Runtime stays usable so the
                # caller can release the reported resources and retry.
                raise RuntimeCloseError(tuple(blockers))
            if self.device_residency is not None:
                self.device_residency.close(wait=wait)
                if self._owns_device_pool:
                    self.device_pool.close(wait=wait)
            try:
                if self._durability is not None and not self._durability.crashed:
                    self._durability.checkpoint(self)
            finally:
                if self._durability is not None:
                    self._durability.close()
                self.page_store.close()
                # 显式 ledger_path 在关闭时追加落盘，便于实验直接取事件流。
                self._flush_resource_ledger()
                self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is None:
            self.close(wait=True)
        else:
            try:
                self.close(wait=True)
            except Exception as cleanup_exc:
                add_note = getattr(exc, "add_note", None)
                if add_note is not None:
                    add_note(
                        f"GMMR cleanup failed: "
                        f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                    )
        return False
