# Transaction 组合根：构造、守卫、设备候选入口与回滚/清理生命周期。

from __future__ import annotations

from time import monotonic_ns
from uuid import uuid4

from ...errors import SnapshotClosed
from ...storage.staging import PackedStagingStore, StagingStore
from .commit import CommitMixin
from .writer import WriterMixin


class Transaction(WriterMixin, CommitMixin):
    """Copy-on-write transaction over one immutable SegmentVersion.

    Supported operations:
      * overwrite(data): full replacement at the current shape (A)
      * append(axis, data): grow one axis without changing other axes (B)
      * write(region, data): dense partial region update (C)
      * resize(shape): resize within the same rank
      * relayout(descriptor): re-page without changing shape or dtype

    Published PageVersions are immutable. A commit publishes a new Manifest
    with a PageMap that reuses unchanged PageVersions and points changed pages
    at newly allocated PageVersions.
    """

    def __init__(self, runtime, handle):
        self.runtime = runtime
        self.handle = handle
        self.object_id = handle.object_id
        self.backing_tenant = runtime._backing_tenants.get(self.object_id)
        runtime._validate_backing_tenant(self.backing_tenant)
        self.transaction_id = f"transaction-{uuid4().hex}"
        self._telemetry_begin()
        self._retained_candidate_keys = {}
        self._candidate_cleanup_errors = []
        self.base_snapshot = handle.snapshot()
        try:
            self.base_manifest = runtime.manifest_store.get_manifest(
                self.base_snapshot.manifest_id
            )
            self.base_segment = runtime.manifest_store.get_segment(
                self.base_manifest.segment_version_id
            )
            self.base_descriptor = self.base_segment.require_descriptor()
            self._staged_pages = (
                PackedStagingStore(runtime.disk_store, tenant_id=self.backing_tenant)
                if runtime.budget is not None
                else StagingStore()
            )
        except BaseException:
            # The base Snapshot is a GC root. Leaking it here would make the
            # Runtime impossible to close after any constructor failure.
            self.base_snapshot.close()
            self._telemetry_end("failed")
            raise
        self.descriptor = self.base_descriptor
        self._closed = False
        self._published = False
        self._relayout_applied = False
        self._device_candidate = None
        self._device_candidate_failed = False
        self._device_tile_cleanup = None
        self._device_pipeline = None
        self._completion = None

    def _ensure_open(self, *, for_rollback=False):
        if self._closed:
            raise RuntimeError("Transaction is closed")
        if self.base_snapshot.closed and not for_rollback:
            raise SnapshotClosed("Transaction base Snapshot is closed")
        if self._published and not for_rollback:
            raise RuntimeError("Transaction already published; only cleanup is allowed")
        if not for_rollback:
            if self._device_pipeline is not None:
                raise RuntimeError("Transaction has an active device pipeline")
            if self._device_candidate is not None:
                raise RuntimeError("Transaction has an active device candidate")
            if self._device_candidate_failed:
                raise RuntimeError("Device candidate failed; transaction must roll back")

    def reserve_update_pages(self, coordinates, *, _tile_entries=0):
        """Experimental: reserve a fixed, once-written set of output Pages."""
        self._ensure_open()
        if type(self) is not Transaction:
            raise ValueError("completion reservations require an ordinary Transaction")
        from ...planning.batch.completion import CompletionReservation
        self._completion = CompletionReservation(self, coordinates, tile_entries=_tile_entries)
        return self

    def stage_update(self, spec, policy, kernel, *, sources=(), options=None,
                     coordinates=None, stream=None):
        """Stage a fixed-geometry, independent full-Page update subset.

        Experimental Adapter SPI. No publication occurs here. The caller
        owns this transaction and every additional BoundSource Snapshot
        until execution and any failure cleanup have completed. Repeated
        calls may stage different subsets before one explicit commit.

        Source zero is the immutable transaction base; sources supplied
        here start at index one. Reading earlier private staged output is
        not supported. The kernel must initialize every output element.
        """
        from ...planning.update.update_runtime import stage_bound_pages
        return stage_bound_pages(
            self, spec, policy, kernel, sources=sources, options=options,
            coordinates=coordinates, stream=stream,
        )

    def device_candidate(self, coordinate, *, stream=None):
        """Experimental R2a: write one entire logical Page on the device.

        The context returns a writable typed output view. Fully initialize it
        on the selected stream; never retain or use the view after exit.
        Successful exit stages the page, not a published version.
        """
        self._ensure_open()
        if self._completion is not None:
            raise ValueError("reserved updates require the protected window or CPU write path")
        if type(self) is not Transaction:
            raise NotImplementedError("Device candidates currently require an ordinary Transaction")
        from ...device.candidate import DeviceCandidate
        return DeviceCandidate(self, coordinate, stream=stream)

    def rollback(self):
        self._ensure_open(for_rollback=True)
        started_ns = monotonic_ns()
        try:
            if self._device_pipeline is not None:
                self._device_pipeline.close()
                self._device_pipeline = None
            if self._device_candidate is not None:
                self._device_candidate.discard()
            if self._device_tile_cleanup is not None:
                self._device_tile_cleanup.close()
                self._device_tile_cleanup = None
            if not self._published:
                self._staged_pages.clear()
            if self.runtime.device_residency is not None:
                self.runtime.device_residency._discard_transaction_candidates(
                    self.transaction_id, wait=True
                )
        finally:
            if not self._published:
                self._telemetry_end("aborted")
                self.runtime._record_resource_event(
                    "abort",
                    object_id=self.object_id,
                    logical_version=str(self.base_manifest.generation),
                    transaction_id=self.transaction_id,
                    start_ns=started_ns,
                    end_ns=monotonic_ns(),
                    status="aborted",
                )
        self._close()

    # -- 统一资源事件（只观测） ------------------------------------------
    def _telemetry_begin(self):
        recorder = getattr(self.runtime, "telemetry", None)
        if recorder is None:
            return
        try:
            recorder.begin_transaction(
                self.transaction_id, tenant=self.backing_tenant,
                detail=(("object", self.object_id),),
            )
        except Exception:
            return

    def _telemetry_end(self, status, *, nbytes=0):
        recorder = getattr(self.runtime, "telemetry", None)
        if recorder is None:
            return
        try:
            recorder.end_transaction(self.transaction_id, status, nbytes=nbytes)
        except Exception:
            return

    def _close(self):
        if self._closed:
            return
        # Cleanup steps are independent: a staging-directory failure must not
        # leave the base Snapshot pinned after the visibility root has committed.
        errors = []
        residency_clean = True
        if self.runtime.device_residency is not None:
            try:
                self.runtime.device_residency._discard_transaction_candidates(
                    self.transaction_id, wait=True
                )
            except BaseException as exc:
                residency_clean = False
                errors.append(exc)
        try:
            self._staged_pages.close()
        except BaseException as exc:
            errors.append(exc)
        try:
            self.base_snapshot.close()
        except BaseException as exc:
            errors.append(exc)
        staging_closed = bool(getattr(
            self._staged_pages, "closed", getattr(self._staged_pages, "_closed", False)
        ))
        if residency_clean and staging_closed and self.base_snapshot.closed:
            if self._completion is not None:
                self._completion.close()
                self._completion = None
            self._closed = True
        if errors:
            primary = errors[0]
            for extra in errors[1:]:
                add_note = getattr(primary, "add_note", None)
                if add_note is not None:
                    add_note(f"Additional transaction cleanup failure: {extra}")
            raise primary

    @property
    def staging_disk_bytes(self) -> int:
        return int(getattr(self._staged_pages, "disk_bytes", self._staged_pages.used_bytes))

    @property
    def staging_max_page_buffer_bytes(self) -> int:
        return self._staged_pages.max_materialized_page_bytes

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            try:
                self.rollback()
            except BaseException as cleanup:
                if exc is None:
                    raise
                add_note = getattr(exc, "add_note", None)
                if add_note is not None:
                    add_note(f"Transaction rollback remains incomplete: {cleanup}")
        return False
