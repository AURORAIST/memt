from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

import numpy as np

from ..device.residency import (
    DeviceResidencyStats,
    PageDeviceLease,
    PageResidencyManager,
)
from ..errors import (
    DataCorruption,
    GroupBoundObjectError,
    ObjectNotFound,
    PageVersionNotFound,
    RuntimeClosed,
    RuntimeCloseError,
    SnapshotClosed,
    SnapshotObjectMismatch,
    StorageFailure,
    TransactionConflict,
)
from ..storage.metadata_store import (
    GroupRecord,
    GroupStore,
    ManifestStore,
    ObjectRecord,
    ObjectStore,
    PageVersionStore,
)
from ..storage.storage import DiskStore, HostStore, PageStore, content_checksum
from .descriptor import MatrixDescriptor
from .lifecycle import PageLifecycleManager
from .metadata import Manifest, PageKey, PageMap, PageVersion, SegmentVersion
from .page_resolver import PageResolver
from .region import Region
from .snapshot import Snapshot, SnapshotManager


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


class Runtime:
    """Reference Runtime with a bounded Host working set and file backing tier."""

    DEFAULT_WORKING_SET_BYTES = 64 * 1024 * 1024

    @classmethod
    def open(cls, *, device="auto", budget=None, storage=None, resource_ledger=None):
        """Open the managed, in-process runtime with an automatically owned pool.

        ``storage`` is ``None`` (temporary directory), a ``Path`` (durable
        directory) or a ``StorageConfig``.
        """
        from ..device.device_pool import BytearrayDeviceBackend, DevicePool
        from .budget import ResourceBudget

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
            from ..storage.durability import DurabilityManager, StorageConfig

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

    # -- durable storage -------------------------------------------------- #

    def _restore_from_storage(self):
        state, report = self._durability.recover()
        for page_version, storage in state.pages:
            self.page_version_store.put(page_version)
            if storage.get("kind") == "pack":
                self.disk_store.register_recovered_extent(
                    page_version.page_version_id, storage
                )
            else:
                self.disk_store.register_recovered_page_file(
                    page_version.page_version_id, storage
                )
        for segment in state.segments:
            self.manifest_store.put_segment(segment)
        for manifest in state.manifests:
            self.manifest_store.put_manifest(manifest)
        for record in state.objects:
            self.object_store.create(record)
        for group in state.groups:
            self.group_store.put(group)
        self.recovery_report = report

    def _record_durable_commit(self, prepared, object_id) -> None:
        if self._durability is None:
            return
        self._durability.record(
            self.disk_store,
            pages=prepared.page_versions,
            segments=(prepared.segment,),
            segment_delta_bases=(
                {prepared.segment.segment_version_id: prepared.base_segment_version_id}
                if prepared.base_segment_version_id is not None
                and object_id not in self._unpublished_roots else None
            ),
            manifests=(prepared.manifest,),
            roots=((object_id, prepared.manifest_id),),
        )

    def _validate_commit_baseline(self, object_id, base_manifest_id, *, new_object):
        """Reject a stale Transaction before anything reaches the journal.

        This runs under the commit lock immediately before the journal append, so
        the root cannot change between the check and the in-memory publish. A
        Transaction that loses a write race therefore fails without leaving a
        Root record that recovery would replay as a successful commit.
        """
        if new_object:
            if self._unpublished_roots.get(object_id) != base_manifest_id:
                raise TransactionConflict(
                    f"object {object_id} was published before this Transaction committed"
                )
            return
        try:
            record = self.object_store.get(object_id)
        except ObjectNotFound as exc:
            raise TransactionConflict(
                f"object {object_id} was deleted after this Transaction began"
            ) from exc
        if record.published_manifest_id != base_manifest_id:
            raise TransactionConflict(
                "published Manifest changed after this Transaction began"
            )

    def _publish_prepared_root(
        self, object_id, base_manifest_id, manifest_id, *, new_object
    ) -> None:
        """Switch the in-memory root after its Root record is durable."""
        if new_object:
            try:
                self.object_store.create(ObjectRecord(object_id, manifest_id))
            except ValueError as exc:
                if self._durability is None:
                    raise
                raise self._fail_closed_after_journal(
                    f"object {object_id}"
                ) from exc
            self._unpublished_roots.pop(object_id, None)
            return
        if not self.object_store.compare_and_swap_root(
            object_id, base_manifest_id, manifest_id
        ):
            if self._durability is None:
                raise TransactionConflict(
                    "published Manifest changed after this Transaction began"
                )
            raise self._fail_closed_after_journal(f"object {object_id}")

    def _fail_closed_after_journal(self, label: str) -> StorageFailure:
        """Refuse further writes when a journaled root cannot be published.

        The Root record is already durable, so deleting the candidate data would
        leave recovery pointing at missing Pages. Reopening the Runtime and
        replaying the journal is the only safe way forward.
        """
        if self._durability is not None:
            self._durability.crashed = True
        return StorageFailure(
            f"{label}: durable commit was journaled but its visibility root could "
            "not be published; reopen the Runtime to recover the committed state"
        )

    def _durability_crashed(self) -> bool:
        return self._durability is not None and self._durability.crashed

    def _record_durable_delete(self, object_id: str) -> None:
        if self._durability is None:
            return
        self._durability.record(
            self.disk_store, roots=((object_id, None),), fsync_data=False
        )

    def _record_durable_drops(self, page_version_ids) -> None:
        """Journal GC decisions before the backing files are deleted."""
        if self._durability is None or not page_version_ids:
            return
        self._durability.record(
            self.disk_store, drops=tuple(page_version_ids), fsync_data=False
        )

    def _record_durable_relocations(self, relocated) -> None:
        """Journal new pack locations before the source pack is removed."""
        if self._durability is None or not relocated:
            return
        self._durability.record(
            self.disk_store,
            page_locations=[
                (self.page_version_store.get(page_version_id), storage)
                for page_version_id, storage in relocated
            ],
            fsync_data=False,
        )

    def _maybe_durable_checkpoint(self) -> str | None:
        """Checkpoint after publication and return, rather than hide, degradation."""
        if self._durability is None:
            return None
        if self._durability.crashed:
            return self._durability_error or "durable storage is already marked crashed"
        try:
            self._durability.maybe_checkpoint(self)
        except Exception as exc:
            self._durability.crashed = True
            self._durability_error = f"{type(exc).__name__}: {exc}"
            return self._durability_error
        return None

    @property
    def durability_status(self) -> dict:
        """Observable durability health; an error never implies commit rollback."""
        if self._durability is None:
            return {"enabled": False, "healthy": True, "error": None}
        return {
            "enabled": True,
            "healthy": not self._durability.crashed,
            "error": (self._durability_error or
                      ("durable storage is marked crashed; reopen before writes"
                       if self._durability.crashed else None)),
            "journal_bytes": self._durability.journal_bytes,
            "last_sequence": self._durability.last_seq,
        }

    # -- groups ----------------------------------------------------------- #

    def begin_group(self, handles):
        """Create one visibility root over a fixed set of existing objects."""
        from .group import GroupHandle

        if self._backing_limits is not None:
            raise ValueError("tenant backing does not support group binding")
        handles = tuple(handles)
        if not handles:
            raise ValueError("a group requires at least one object")
        with self._metadata_lock:
            self._ensure_open()
            object_ids = []
            for handle in handles:
                if not isinstance(handle, MemoryHandle) or handle._runtime is not self:
                    raise ValueError("all handles must belong to this Runtime")
                handle._ensure_open()
                if handle.object_id in self._unpublished_roots:
                    raise GroupBoundObjectError(
                        "an unfinished matrix creation cannot join a group"
                    )
                record = self.object_store.get(handle.object_id)
                if record.group_id is not None:
                    raise GroupBoundObjectError(
                        f"object {handle.object_id} is already in group {record.group_id}"
                    )
                object_ids.append(handle.object_id)
            if len(set(object_ids)) != len(object_ids):
                raise ValueError("a group cannot contain the same object twice")

            group_id = f"group-{uuid4().hex}"
            record = GroupRecord(
                group_id=group_id,
                generation=0,
                parent_group_id=None,
                members={
                    object_id: self.object_store.get(object_id).published_manifest_id
                    for object_id in object_ids
                },
            )
            self.group_store.put(record)
            bound = []
            try:
                if self._durability is not None:
                    # Journal before the in-memory binding: recovery derives the
                    # object -> group mapping from the Group record itself.
                    self._durability.record(
                        self.disk_store, groups=(record,), fsync_data=False
                    )
                for object_id in object_ids:
                    self.object_store.bind_group(object_id, group_id)
                    bound.append(object_id)
            except Exception as exc:
                for object_id in bound:
                    self.object_store.bind_group(object_id, None)
                self.group_store.delete(group_id)
                if self._durability is None:
                    raise
                raise self._fail_closed_after_journal(
                    f"group {group_id}"
                ) from exc
        return GroupHandle(self, group_id)

    def open_group(self, group_id: str):
        from .group import GroupHandle

        with self._metadata_lock:
            self._ensure_open()
            self.group_store.get(group_id)
        return GroupHandle(self, group_id)

    def _resolve_manifest_id(self, object_id: str) -> str:
        """Single resolution point for grouped and ungrouped object roots."""
        record = self.object_store.get(object_id)
        if record.group_id is None:
            return record.published_manifest_id
        group = self.group_store.get(record.group_id)
        manifest_id = group.manifest_for(object_id)
        if manifest_id is None:
            raise DataCorruption(
                f"group {record.group_id} has no member {object_id}"
            )
        return manifest_id


    def _lease_page_version(self, page_version, owner):
        if self.lifecycle.state(page_version.page_version_id) == "UNREGISTERED":
            self.lifecycle.register_page_version(page_version.page_version_id)
        return self.lifecycle.acquire(
            page_version,
            owner=owner,
            read_callback=self.page_store.read_page,
        )

    def configure_backing_tenants(self, limits, *, authority=None):
        """Opt-in D0 hard quotas for SSD packs and resident Host cache bytes.

        The worker owns all runtime calls. This is not an authentication API,
        borrowing policy, or a bound on process RSS/transient staging.
        """
        with self._execution_lock, self._metadata_lock:
            self._ensure_open()
            if (self.budget is None or self._storage_config is not None
                    or self._backing_limits is not None or self.object_store.count()
                    or self._unpublished_roots or self.host_store.used_bytes
                    or self.disk_store.used_bytes or self.disk_store.reserved_payload_bytes):
                raise ValueError("backing tenants require an empty managed temporary Runtime")
            normalized = {}
            for tenant, pair in dict(limits).items():
                values = dict(pair)
                if (not isinstance(tenant, str) or not tenant or set(values) != {"host", "ssd"}
                        or any(type(n) is not int or n < 0 for n in values.values())):
                    raise ValueError("invalid backing tenant limits")
                normalized[tenant] = values
            caps = {"host": self.page_store.cache.capacity_bytes, "ssd": self.budget.storage_bytes}
            if not normalized:
                raise ValueError("backing quotas must be nonempty")
            if authority is None:
                if any(sum(v[p] for v in normalized.values()) > caps[p] for p in caps):
                    raise ValueError("backing quotas exceed managed capacity")
            else:
                if (frozenset(normalized) != authority.tenants
                        or any(authority.budgets.get(p) != caps[p] for p in caps)
                        or any(v != caps for v in normalized.values())):
                    raise ValueError("unified backing requires identical U2 capacities and tenant identities")
            self.disk_store.configure_tenants({k: v["ssd"] for k, v in normalized.items()}, authority=authority)
            self.page_store.cache.configure_tenants(
                {k: v["host"] for k, v in normalized.items()}, self.disk_store.tenant_for_page,
                authority=authority,
            )
            self._backing_limits = normalized

    def _validate_backing_tenant(self, tenant_id):
        if self._backing_limits is None:
            if tenant_id is not None:
                raise ValueError("configure backing tenants first")
        elif tenant_id not in self._backing_limits:
            raise ValueError("registered backing tenant required")

    def create_matrix(self, descriptor: MatrixDescriptor, initial_data=None, *, chunks=None, tenant_id=None):
        self._validate_backing_tenant(tenant_id)
        if self.budget is not None:
            from .managed import create_matrix

            with self._execution_lock:
                return create_matrix(self, descriptor, initial_data, chunks, tenant_id=tenant_id)
        if chunks is not None:
            raise ValueError("chunked import requires Runtime.open()")
        with self._metadata_lock:
            return self._create_matrix_locked(descriptor, initial_data)

    def create_grouped_matrices(self, items):
        """Create several matrices and bind them into one group in one commit.

        ``items`` is an iterable of ``(MatrixDescriptor, initial_data)`` pairs.
        Every Page shares one pack and one journal append, so an N-tensor
        snapshot pays one data fsync and one metadata fsync instead of one per
        matrix plus one for the group. Returns ``(handles, group_id)``.
        """
        if self._backing_limits is not None:
            raise ValueError("tenant backing does not support grouped creation")
        items = list(items)
        if not items:
            raise ValueError("create_grouped_matrices requires at least one matrix")
        if self.budget is None:
            with self._execution_lock:
                handles = [
                    self.create_matrix(descriptor, data) for descriptor, data in items
                ]
                group_id = self.begin_group(handles).group_id
            return handles, group_id
        from .managed import create_grouped_matrices as _create_grouped_matrices

        with self._execution_lock:
            return _create_grouped_matrices(self, items)

    def map(self, operation, *sources, destination=None, output_descriptor=None,
            execution="auto", tile_shape=None):
        """Apply an operation with bounded resources and one atomic publication."""
        from .managed import execute_map

        with self._execution_lock:
            return execute_map(self, operation, sources, destination, output_descriptor, execution, tile_shape)

    def reduce(self, source, reducer=None):
        from .managed import execute_reduce

        with self._execution_lock:
            return execute_reduce(self, source, reducer)

    def execute_update(self, handle, operator, *, sources=(), options=None,
                       successor_regions=None, stream=None):
        """Execute an independent-page adapter update and publish on success.

        The destination base is input zero. Additional managed handles are
        captured atomically with that base. The Runtime owns the ordinary
        transaction and its snapshots; no automatic retry is performed.
        """
        from ..planning.update_runtime import execute_update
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
            from ..errors import ResourceBudgetExceeded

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
            from ..errors import ResourceBudgetExceeded

            self.collect_garbage()
            if self.disk_store.used_bytes + self.disk_store.reserved_payload_bytes + requested > self.budget.storage_bytes:
                raise ResourceBudgetExceeded("candidate data exceeds available runtime storage budget")

    def _create_matrix_locked(self, descriptor: MatrixDescriptor, initial_data=None):
        self._ensure_open()
        if initial_data is None:
            array = None
        else:
            array = np.asarray(initial_data, dtype=np.dtype(descriptor.dtype))
            if tuple(array.shape) != descriptor.shape:
                raise ValueError(
                    f"initial_data shape {tuple(array.shape)} != descriptor shape {descriptor.shape}"
                )

        object_id = f"object-{uuid4().hex}"
        segment_id = f"segment-{uuid4().hex}"
        page_entries = []
        created_page_version_ids = []
        created_page_versions = []

        # Each logical Page is written independently to the backing tier.
        # Host residency is controlled separately by the bounded PageCache.
        try:
            for page_info in PageResolver.enumerate_pages(object_id, segment_id, descriptor):
                region = page_info.valid_region
                slices = tuple(slice(s, e) for s, e in zip(region.starts, region.stops))
                if array is None:
                    payload = np.zeros(region.shape, dtype=np.dtype(descriptor.dtype))
                else:
                    payload = np.array(array[slices], copy=True, order="C")

                page_version = PageVersion(
                    page_version_id=f"page-version-{uuid4().hex}",
                    page_key=page_info.page_key,
                    content_generation=0,
                    valid_region=region,
                    dtype=descriptor.dtype,
                    content_checksum=content_checksum(payload),
                )
                self.lifecycle.register_page_version(
                    page_version.page_version_id, pending=True
                )
                created_page_version_ids.append(page_version.page_version_id)
                created_page_versions.append(page_version)
                self.page_version_store.put(page_version)
                self.page_store.create_page(page_version, payload)
                page_entries.append((page_info.page_key, page_version.page_version_id))
        except Exception:
            for page_version_id in reversed(created_page_version_ids):
                self.page_store.release_page_version(page_version_id)
                self.page_version_store.delete(page_version_id)
                self.lifecycle.forget_unpublished(page_version_id)
            raise

        segment = None
        manifest = None
        try:
            page_map = PageMap(tuple(page_entries))
            segment = SegmentVersion(
                segment_version_id=f"segment-version-{uuid4().hex}",
                shape=descriptor.shape,
                layout_epoch=descriptor.layout.layout_epoch,
                page_map=page_map,
                segment_id=segment_id,
                descriptor=descriptor,
            )
            self.manifest_store.put_segment(segment)

            manifest = Manifest(
                manifest_id=f"manifest-{uuid4().hex}",
                object_id=object_id,
                generation=0,
                parent_manifest_id=None,
                segment_version_id=segment.segment_version_id,
            )
            self.manifest_store.put_manifest(manifest)
            self.object_store.create(
                ObjectRecord(
                    object_id=object_id,
                    published_manifest_id=manifest.manifest_id,
                )
            )
        except Exception:
            if manifest is not None:
                self.manifest_store.delete_manifest(manifest.manifest_id)
            if segment is not None:
                self.manifest_store.delete_segment(segment.segment_version_id)
            for page_version_id in reversed(created_page_version_ids):
                self.page_store.release_page_version(page_version_id)
                self.page_version_store.delete(page_version_id)
                self.lifecycle.forget_unpublished(page_version_id)
            raise

        if self._durability is not None:
            try:
                self._durability.record(
                    self.disk_store,
                    pages=created_page_versions,
                    segments=(segment,),
                    manifests=(manifest,),
                    roots=((object_id, manifest.manifest_id),),
                )
            except Exception:
                if self._durability_crashed():
                    # The journal tail is unknown: deleting the data would make
                    # recovery reference missing Pages. Keep everything and let
                    # the restart replay what is actually durable.
                    for page_version_id in created_page_version_ids:
                        try:
                            self.lifecycle.release_pending(page_version_id)
                        except RuntimeError:
                            continue
                    raise
                self.manifest_store.delete_manifest(manifest.manifest_id)
                self.manifest_store.delete_segment(segment.segment_version_id)
                for page_version_id in reversed(created_page_version_ids):
                    self.page_store.release_page_version(page_version_id)
                    self.page_version_store.delete(page_version_id)
                    self.lifecycle.forget_unpublished(page_version_id)
                raise

        for page_version_id in created_page_version_ids:
            self.lifecycle.release_pending(page_version_id)
        return MemoryHandle(self, object_id)

    def create_empty_matrix(self, descriptor: MatrixDescriptor, *, tenant_id=None):
        """Create an unpublished-data matrix shell for a streaming transaction.

        The initial Manifest contains an empty PageMap. The caller must populate
        every logical Page before the first successful commit. This avoids
        materializing a full zero-filled matrix merely to overwrite it tile by tile.
        """
        if not isinstance(descriptor, MatrixDescriptor):
            raise TypeError("descriptor must be a MatrixDescriptor")
        with self._metadata_lock:
            self._ensure_open()
            self._validate_backing_tenant(tenant_id)
            object_id = f"object-{uuid4().hex}"
            segment_id = f"segment-{uuid4().hex}"
            segment = SegmentVersion(
                segment_version_id=f"segment-version-{uuid4().hex}",
                shape=descriptor.shape,
                layout_epoch=descriptor.layout.layout_epoch,
                page_map=PageMap(()),
                segment_id=segment_id,
                descriptor=descriptor,
            )
            manifest = Manifest(
                manifest_id=f"manifest-{uuid4().hex}",
                object_id=object_id,
                generation=0,
                parent_manifest_id=None,
                segment_version_id=segment.segment_version_id,
            )
            self.manifest_store.put_segment(segment)
            try:
                self.manifest_store.put_manifest(manifest)
                if self.budget is not None:
                    self._unpublished_roots[object_id] = manifest.manifest_id
                else:
                    self.object_store.create(
                        ObjectRecord(
                            object_id=object_id,
                            published_manifest_id=manifest.manifest_id,
                        )
                    )
            except Exception:
                self.manifest_store.delete_manifest(manifest.manifest_id)
                self.manifest_store.delete_segment(segment.segment_version_id)
                raise
            if tenant_id is not None:
                self._backing_tenants[object_id] = tenant_id
            return MemoryHandle(self, object_id)

    def delete_matrix(self, matrix):
        """Remove a matrix root and collect data no longer retained by Snapshots.

        ``matrix`` may be a MemoryHandle owned by this Runtime or an object ID.
        Existing Snapshots remain valid until they close.
        """
        if isinstance(matrix, MemoryHandle):
            if matrix._runtime is not self:
                raise ValueError("MemoryHandle belongs to another Runtime")
            object_id = matrix.object_id
            handle = matrix
        elif isinstance(matrix, str) and matrix:
            object_id = matrix
            handle = None
        else:
            raise TypeError("matrix must be a MemoryHandle or non-empty object ID")
        with self._metadata_lock:
            self._ensure_open()
            if object_id in self._unpublished_roots:
                del self._unpublished_roots[object_id]
            else:
                record = self.object_store.get(object_id)
                if record.group_id is not None:
                    raise GroupBoundObjectError(
                        f"object {object_id} belongs to group {record.group_id}; "
                        "use GroupHandle.delete() instead"
                    )
                # Journal the removal first: a failed durable append must leave
                # the live Runtime unchanged instead of reporting one outcome to
                # the caller and another after a restart.
                self._record_durable_delete(object_id)
                self.object_store.delete(object_id)
            self._backing_tenants.pop(object_id, None)
            if handle is not None:
                handle.close()
            return self.collect_garbage()

    def delete_group_and_objects(self, group_id, object_ids):
        """Delete one group and its member matrices in a single commit.

        One journal append records the group removal and every object root
        deletion together, then one GC pass reclaims whatever became
        unreachable. This replaces ``GroupHandle.delete()`` followed by one
        ``delete_matrix()`` call per tensor: an N-tensor overwrite pays one
        delete fsync and one reclamation fsync instead of one per object plus
        one per GC pass.

        ``group_id`` may be ``None`` to delete only the listed objects. The
        crash-safety contract matches :meth:`delete_matrix` and
        :meth:`GroupHandle.delete`: the deletion decision is journaled before
        any in-memory mutation, so a failed append leaves the live Runtime
        unchanged. A missing group or object raises ``GroupNotFound`` /
        ``ObjectNotFound`` without touching state; callers that tolerate
        partially-absent targets (rollback paths) catch those themselves.
        """
        object_ids = tuple(dict.fromkeys(object_ids))
        with self._metadata_lock:
            self._ensure_open()
            # Resolve the group and validate every object before anything is
            # journaled, so a missing target is a no-op failure: nothing durable
            # is written and the live state is untouched.
            group_record = None
            if group_id is not None:
                group_record = self.group_store.get(group_id)
            for object_id in object_ids:
                record = self.object_store.get(object_id)
                if record.group_id != group_id or (
                    group_record is not None and object_id not in group_record.members
                ):
                    raise GroupBoundObjectError(
                        f"object {object_id} does not belong to deletion group {group_id}"
                    )
            if group_record is not None:
                for member_id in group_record.members:
                    if self.object_store.get(member_id).group_id != group_id:
                        raise DataCorruption("inconsistent group membership before deletion")

            if self._durability is not None:
                self._durability.record(
                    self.disk_store,
                    roots=tuple((object_id, None) for object_id in object_ids),
                    deleted_group_ids=(group_id,) if group_id is not None else (),
                    fsync_data=False,
                )
            # The decision is durable: mutate memory. Delete the group first so
            # its members are unbound before their object records are removed,
            # mirroring GroupHandle.delete() -> delete_matrix() ordering.
            if group_id is not None:
                self.group_store.delete(group_id)
                for member_id in group_record.members:
                    try:
                        self.object_store.bind_group(member_id, None)
                    except ObjectNotFound:
                        # Already-deleted members need no unbinding.
                        continue
            for object_id in object_ids:
                self.object_store.delete(object_id)
            return self.collect_garbage()

    def open_matrix(self, object_id: str):
        self._ensure_open()
        self.object_store.get(object_id)
        return MemoryHandle(self, object_id)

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
            return {"sampled_at_ns": sampled_ns, **{f"{tier}_bytes": value for tier, value in values.items()}}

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


class MemoryHandle:
    def __init__(self, runtime: Runtime, object_id: str):
        self._runtime = runtime
        self.object_id = object_id
        self._closed = False

    def _ensure_open(self):
        self._runtime._ensure_open()
        if self._closed:
            raise RuntimeClosed("MemoryHandle is closed")

    def _validate_snapshot(self, snapshot):
        if not isinstance(snapshot, Snapshot):
            raise TypeError("snapshot must be a Snapshot created by this Runtime")
        if snapshot.closed:
            raise SnapshotClosed("Snapshot has been closed")
        if (snapshot.runtime_id != self._runtime.runtime_id
                or snapshot.object_id != self.object_id):
            raise SnapshotObjectMismatch("Snapshot does not belong to this MemoryObject")
        if not self._runtime.snapshot_manager.is_active(snapshot):
            raise SnapshotClosed("Snapshot is not registered as active in this Runtime")

    def descriptor(self, snapshot=None) -> MatrixDescriptor:
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            self._validate_snapshot(snap)
            manifest = self._runtime.manifest_store.get_manifest(snap.manifest_id)
            segment = self._runtime.manifest_store.get_segment(manifest.segment_version_id)
            return segment.require_descriptor()
        finally:
            if owns_snapshot:
                snap.close()

    def begin_transaction(self):
        self._ensure_open()
        if self.object_id not in self._runtime._unpublished_roots:
            record = self._runtime.object_store.get(self.object_id)
            if record.group_id is not None:
                raise GroupBoundObjectError(
                    f"object {self.object_id} belongs to group {record.group_id}; "
                    "use GroupHandle.transaction() instead"
                )
        from .transaction import Transaction
        return Transaction(self._runtime, self)

    def snapshot(self):
        self._ensure_open()
        with self._runtime._metadata_lock:
            provisional = self._runtime._unpublished_roots.get(self.object_id)
            manifest_id = (provisional if provisional is not None
                           else self._runtime._resolve_manifest_id(self.object_id))
            manifest = self._runtime.manifest_store.get_manifest(
                manifest_id
            )
            return self._runtime.snapshot_manager.open(
                self.object_id, manifest.manifest_id, manifest.generation
            )

    def _resolve_page_version(self, coordinate, snapshot):
        if snapshot.closed:
            raise SnapshotClosed("Snapshot has been closed")
        self._validate_snapshot(snapshot)
        manifest = self._runtime.manifest_store.get_manifest(snapshot.manifest_id)
        segment = self._runtime.manifest_store.get_segment(manifest.segment_version_id)
        descriptor = segment.require_descriptor()
        coordinate = tuple(coordinate)
        if len(coordinate) != descriptor.rank:
            raise ValueError("Page coordinate rank does not match matrix rank")
        grid = descriptor.page_grid
        if any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= limit
            for index, limit in zip(coordinate, grid)
        ):
            raise IndexError(
                f"Page coordinate {coordinate} is outside page grid {grid}"
            )
        key = PageKey(self.object_id, segment.segment_id, coordinate)
        page_version_id = segment.page_map.require(key)
        page_version = self._runtime.page_version_store.get(page_version_id)
        if page_version.page_key != key:
            raise DataCorruption(f"PageMap key does not match PageVersion {page_version_id}")
        if page_version.dtype != descriptor.dtype:
            raise DataCorruption(
                f"PageVersion dtype {page_version.dtype} != descriptor dtype {descriptor.dtype}"
            )
        if page_version.valid_region != descriptor.page_valid_region(coordinate):
            raise DataCorruption(f"PageVersion valid region mismatch for {page_version_id}")
        return page_version

    def lease_page(self, coordinate, snapshot=None, owner="user"):
        """Acquire a CPU PageLease for one logical Page in a Snapshot."""
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return self._runtime._lease_page_version(page_version, owner)
        finally:
            if owns_snapshot:
                snap.close()

    def prefetch_device_page(self, coordinate, snapshot=None):
        """Synchronously materialize a PageVersion in the attached DevicePool."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.prefetch(page_version)
        finally:
            if owns_snapshot:
                snap.close()

    def lease_device_page(
        self, coordinate, snapshot=None, owner="device-kernel"
    ) -> PageDeviceLease:
        """Acquire a PageLease + DeviceLease for GPU use of one immutable Page."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.lease_page(page_version, owner=owner)
        finally:
            if owns_snapshot:
                snap.close()

    def lease_device_page_async(
        self, coordinate, snapshot=None, *, staging_pool, copy_stream, owner="device-prefetch"
    ) -> PageDeviceLease:
        """Acquire a PageDeviceLease while uploading its replica on a copy Stream."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.lease_page_async(
                    page_version,
                    staging_pool=staging_pool,
                    copy_stream=copy_stream,
                    owner=owner,
                )
        finally:
            if owns_snapshot:
                snap.close()

    def read_device_page(self, coordinate, snapshot=None) -> np.ndarray:
        """Synchronously read back a verified copy of a device-resident Page."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.readback(page_version)
        finally:
            if owns_snapshot:
                snap.close()

    def evict_device_page(self, coordinate, snapshot=None) -> bool:
        """Evict only the device cache replica; logical PageVersion data remains intact."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.evict(page_version.page_version_id)
        finally:
            if owns_snapshot:
                snap.close()

    def iter_pages(self, region: Region | None = None, snapshot=None):
        """Yield (global Page intersection Region, payload) without assembling the matrix.

        The yielded payload is a caller-owned copy. If no Snapshot is supplied,
        this generator owns and closes one after exhaustion or explicit close.
        """
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            if snap.closed:
                raise SnapshotClosed("Snapshot has been closed")
            if snap.runtime_id != self._runtime.runtime_id:
                raise SnapshotObjectMismatch("Snapshot belongs to another Runtime")
            if snap.object_id != self.object_id:
                raise SnapshotObjectMismatch("Snapshot belongs to another MemoryObject")

            manifest = self._runtime.manifest_store.get_manifest(snap.manifest_id)
            if manifest.object_id != self.object_id:
                raise SnapshotObjectMismatch("Manifest belongs to another MemoryObject")
            segment = self._runtime.manifest_store.get_segment(
                manifest.segment_version_id
            )
            descriptor = segment.require_descriptor()
            requested = Region.full(descriptor.shape) if region is None else region
            if requested.rank != descriptor.rank:
                raise ValueError("read Region rank does not match MatrixDescriptor")
            requested.validate_within(descriptor.shape)

            fragments = PageResolver.iter_resolve(
                self.object_id, segment.segment_id, requested, descriptor
            )
            for fragment in fragments:
                page_version_id = segment.page_map.require(fragment.page_key)
                page_version = self._runtime.page_version_store.get(page_version_id)
                if page_version.page_key != fragment.page_key:
                    raise DataCorruption(
                        f"PageMap key does not match PageVersion {page_version_id}"
                    )
                if page_version.dtype != descriptor.dtype:
                    raise DataCorruption(
                        f"PageVersion dtype {page_version.dtype} != descriptor dtype {descriptor.dtype}"
                    )
                expected_valid_region = descriptor.page_valid_region(
                    fragment.page_key.coordinate
                )
                if page_version.valid_region != expected_valid_region:
                    raise DataCorruption(
                        f"PageVersion valid region mismatch for {page_version_id}"
                    )
                with self._runtime._lease_page_version(
                    page_version, owner="iter_pages"
                ) as lease:
                    page_payload = lease.read()
                    local = fragment.page_local_region
                    slices = tuple(
                        slice(start, stop)
                        for start, stop in zip(local.starts, local.stops)
                    )
                    payload = np.array(
                        page_payload[slices], copy=True, order="C"
                    )
                yield fragment.global_region, payload
        finally:
            if owns_snapshot:
                snap.close()

    def read(self, region: Region | None = None, snapshot=None) -> np.ndarray:
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            descriptor = self.descriptor(snapshot=snap)
            requested = Region.full(descriptor.shape) if region is None else region
            if requested.rank != descriptor.rank:
                raise ValueError("read Region rank does not match MatrixDescriptor")
            requested.validate_within(descriptor.shape)

            if self._runtime.budget is not None:
                from collections import OrderedDict

                from ..errors import ResourceBudgetExceeded
                from .region_execution import read_into

                scratch = max(1, min(64 << 10, self._runtime._host_window // 4))
                if requested.size * descriptor.itemsize + scratch > self._runtime._host_window:
                    raise ResourceBudgetExceeded("read exceeds the Host window; use smaller regions or iter_pages()")
                output = np.empty(requested.shape, dtype=np.dtype(descriptor.dtype))
                read_into(
                    self, snap, descriptor, requested, output, OrderedDict(), scratch,
                    verification=self._runtime.page_store.verification,
                )
                return output
            output = np.empty(requested.shape, dtype=np.dtype(descriptor.dtype))
            for global_region, payload in self.iter_pages(requested, snapshot=snap):
                output_slices = tuple(
                    slice(start - request_start, stop - request_start)
                    for start, stop, request_start in zip(
                        global_region.starts, global_region.stops, requested.starts
                    )
                )
                output[output_slices] = payload
            return output
        finally:
            if owns_snapshot:
                snap.close()

    def close(self):
        self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
