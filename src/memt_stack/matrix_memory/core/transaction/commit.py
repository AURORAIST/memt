# 事务提交协议：候选版本准备、journal 定序、可见性切换与清理。

from __future__ import annotations

from time import monotonic_ns
from uuid import uuid4

from ..._internal import check_metadata_room
from ...storage.staging import PackedStagingStore
from ...storage.storage import content_checksum
from ..metadata import Manifest, PageMap, PageVersion, SegmentVersion
from ..page_resolver import PageResolver
from .types import CommitResult, PreparedCommit


class CommitMixin:
    """Transaction 的 prepare/commit 流程。"""

    def commit(self) -> CommitResult:
        started_ns = monotonic_ns()
        with self.runtime._metadata_lock:
            try:
                result = self._commit_locked()
            except BaseException as exc:
                self.runtime._record_resource_event(
                    "commit",
                    object_id=self.object_id,
                    logical_version=str(self.base_manifest.generation),
                    transaction_id=self.transaction_id,
                    start_ns=started_ns,
                    end_ns=monotonic_ns(),
                    status="failed",
                    reason=type(exc).__name__,
                    metadata={"error": str(exc)},
                )
                raise
            self.runtime._record_resource_event(
                "commit",
                object_id=self.object_id,
                logical_version=str(result.generation),
                transaction_id=self.transaction_id,
                bytes=result.published_payload_bytes,
                start_ns=started_ns,
                end_ns=monotonic_ns(),
                status="committed" if result.committed else "noop",
                metadata={
                    "changed_pages": result.changed_pages,
                    "reused_pages": result.reused_pages,
                    "candidate_payload_bytes_written": (
                        result.candidate_payload_bytes_written),
                    "cleanup_error_count": len(result.cleanup_errors),
                },
            )
        # 在锁外补一次占用采样，使 byte-seconds 有周期性锚点；观测失败
        # 不得影响提交结果。
        if getattr(self.runtime, "resource_ledger", None) is not None:
            try:
                self.runtime.sample_resource_usage()
            except Exception:
                pass
        return result

    def _prepare_versions(self) -> PreparedCommit:
        """Create unreferenced candidate metadata for this transaction."""
        self._ensure_open()
        new_generation = self.base_manifest.generation + 1
        new_segment_id = self.base_segment.segment_id
        page_entries = []
        created_page_versions = []
        segment_version_id = None
        manifest_id = None
        changed_pages = 0
        reused_pages = 0
        packed = isinstance(self._staged_pages, PackedStagingStore)
        published_payload_bytes = 0
        staged_keys = self._staged_pages.keys()
        incremental = (self.descriptor == self.base_descriptor
                       and len(self.base_segment.page_map) == self.descriptor.page_count)

        try:
            # A balanced tree has at most bit_length(N) nodes per path.
            # Charge a conservative bound before constructing any new nodes.
            n = self.descriptor.page_count
            nodes = min(n, len(staged_keys) * n.bit_length()) if incremental else n
            requested = nodes + len(staged_keys) + 2 + int(self.object_id in self.runtime._unpublished_roots)
            if self._completion is not None:
                self._completion.consume_publish(requested)
            check_metadata_room(self.runtime, requested)
            if packed:
                self._staged_pages.seal()
            if incremental:
                from ..metadata import PageKey
                from ..page_resolver import PageInfo
                pages = (PageInfo(PageKey(self.object_id, new_segment_id, q),
                                  self.descriptor.page_valid_region(q)) for q in staged_keys)
            else:
                pages = PageResolver.enumerate_pages(self.object_id, new_segment_id, self.descriptor)
            for page_info in pages:
                coordinate = page_info.page_key.coordinate
                if self._staged_pages.contains(coordinate):
                    staged = (self._staged_pages.extent(coordinate) if packed
                              else self._staged_pages.get(coordinate))
                    page_version = PageVersion(
                        page_version_id=f"page-version-{uuid4().hex}",
                        page_key=page_info.page_key,
                        content_generation=new_generation,
                        valid_region=page_info.valid_region,
                        dtype=self.descriptor.dtype,
                        content_checksum=staged.checksum if packed else content_checksum(staged),
                    )
                    self.runtime.lifecycle.register_page_version(
                        page_version.page_version_id, pending=True
                    )
                    created_page_versions.append(page_version)
                    self.runtime.page_version_store.put(page_version)
                    if packed:
                        self.runtime.disk_store.adopt_extent(page_version, staged)
                        published_payload_bytes += staged.length
                    else:
                        self.runtime.page_store.create_page(page_version, staged)
                    page_entries.append(
                        (page_info.page_key, page_version.page_version_id)
                    )
                    changed_pages += 1
                    continue

                if (self.descriptor.page_shape != self.base_descriptor.page_shape
                        or self.descriptor.layout != self.base_descriptor.layout):
                    raise RuntimeError("Relayout Page must have a staged payload")

                old_page_version_id = self.base_segment.page_map.get(page_info.page_key)
                if old_page_version_id is None:
                    raise RuntimeError(
                        f"new logical Page {coordinate} has no staged payload"
                    )
                old_page_version = self.runtime.page_version_store.get(
                    old_page_version_id
                )
                if (
                    old_page_version.valid_region != page_info.valid_region
                    or old_page_version.dtype != self.descriptor.dtype
                ):
                    raise RuntimeError(
                        f"Page {coordinate} changed geometry but was not staged"
                    )
                page_entries.append((page_info.page_key, old_page_version_id))
                reused_pages += 1

            if incremental:
                new_page_map = self.base_segment.page_map.replace_existing(dict(page_entries))
                reused_pages = len(new_page_map) - changed_pages
            else:
                new_page_map = PageMap(tuple(page_entries))
            new_segment = SegmentVersion(
                segment_version_id=f"segment-version-{uuid4().hex}",
                shape=self.descriptor.shape,
                layout_epoch=self.descriptor.layout.layout_epoch,
                page_map=new_page_map,
                segment_id=new_segment_id,
                descriptor=self.descriptor,
            )
            self.runtime.manifest_store.put_segment(new_segment)
            segment_version_id = new_segment.segment_version_id

            new_manifest = Manifest(
                manifest_id=f"manifest-{uuid4().hex}",
                object_id=self.object_id,
                generation=new_generation,
                parent_manifest_id=self.base_manifest.manifest_id,
                segment_version_id=segment_version_id,
            )
            self.runtime.manifest_store.put_manifest(new_manifest)
            manifest_id = new_manifest.manifest_id
        except Exception:
            self._discard_versions(created_page_versions, segment_version_id, manifest_id)
            raise

        return PreparedCommit(
            manifest=new_manifest,
            segment=new_segment,
            page_versions=tuple(created_page_versions),
            changed_pages=changed_pages,
            reused_pages=reused_pages,
            published_payload_bytes=published_payload_bytes,
            base_segment_version_id=(self.base_segment.segment_version_id if incremental else None),
        )

    def _discard_versions(self, page_versions, segment_version_id, manifest_id) -> None:
        if manifest_id is not None:
            self.runtime.manifest_store.delete_manifest(manifest_id)
        if segment_version_id is not None:
            self.runtime.manifest_store.delete_segment(segment_version_id)
        for page_version in reversed(page_versions):
            self.runtime.page_store.discard_page_version(page_version.page_version_id)
            self.runtime.page_version_store.delete(page_version.page_version_id)
            self.runtime.lifecycle.forget_unpublished(page_version.page_version_id)

    def _release_pending_best_effort(self, page_versions) -> None:
        """Crash path: cleanup must never mask the injected failure."""
        for page_version in page_versions:
            try:
                self.runtime.lifecycle.release_pending(page_version.page_version_id)
            except RuntimeError:
                # The pending flag was already released; nothing to undo.
                continue

    def _discard_prepared(self, prepared: PreparedCommit | None) -> None:
        if prepared is None:
            return
        self._discard_versions(
            prepared.page_versions, prepared.segment.segment_version_id,
            prepared.manifest.manifest_id,
        )

    def _commit_locked(self) -> CommitResult:
        self._ensure_open()
        if self._completion is not None:
            self._completion.validate_coverage(self)
        new_object = self.object_id in self.runtime._unpublished_roots
        if not new_object and not self._staged_pages and self.descriptor == self.base_descriptor:
            return CommitResult(
                manifest_id=self.base_manifest.manifest_id,
                generation=self.base_manifest.generation,
                changed_pages=0,
                reused_pages=len(self.base_segment.page_map),
                committed=False,
                cleanup_errors=self._finish_commit(),
            )

        prepared = None
        journal_committed = False
        try:
            prepared = self._prepare_versions()
            # Durable commit protocol, in this order:
            #   1. re-validate the baseline (still under the commit lock),
            #   2. fsync candidate data, then append page/segment/manifest/root
            #      records to the journal — the durable commit point,
            #   3. switch the visibility root in memory.
            # Validating first means a Transaction that lost a write race fails
            # before the journal records its Root: no recoverable trace, no
            # candidate Pages deleted underneath a Root that claims them.
            self.runtime._validate_commit_baseline(
                self.object_id, self.base_manifest.manifest_id, new_object=new_object,
            )
            self.runtime._record_durable_commit(prepared, self.object_id)
            journal_committed = self.runtime._durability is not None
            self.runtime._publish_prepared_root(
                self.object_id, self.base_manifest.manifest_id,
                prepared.manifest_id, new_object=new_object,
            )
        except BaseException as error:
            if journal_committed or self.runtime._durability_crashed():
                # Never discard backing data after the durable decision or an
                # ambiguous append. A reopen is required before another write.
                self._published = True
                if journal_committed:
                    self.runtime._durability.crashed = True
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note("Durable commit recorded; reopen before retrying")
                # A simulated crash leaves on-disk state exactly as it was.
                # Pending flags are process-local, so releasing them is safe.
                if prepared is not None:
                    self._release_pending_best_effort(prepared.page_versions)
                try:
                    self._close()
                except BaseException as cleanup:
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note(f"Transaction cleanup remains incomplete: {cleanup}")
                raise
            try:
                self._discard_prepared(prepared)
            finally:
                self._close()
            raise

        # The root switch is the commit point. Cleanup errors must not make
        # callers retry a write that has already published.
        self._published = True
        adoption_errors = []
        checkpoint_error = self.runtime._maybe_durable_checkpoint()
        if checkpoint_error is not None:
            adoption_errors.append(f"post-publication checkpoint: {checkpoint_error}")
        if self.runtime.retain_backed_outputs and self.runtime.device_residency is not None:
            try:
                adoption_errors.extend(self.runtime.device_residency._adopt_backed_candidates(
                    self.transaction_id,
                    prepared.page_versions,
                    layout_epoch=prepared.segment.layout_epoch,
                    stage_receipts={
                        coordinate: self._staged_pages.receipt(coordinate)
                        for coordinate in self._staged_pages.keys()
                        if hasattr(self._staged_pages, "receipt")
                    },
                ))
            except Exception as exc:
                adoption_errors.append(f"candidate adoption: {type(exc).__name__}: {exc}")
        return CommitResult(
            manifest_id=prepared.manifest_id,
            generation=prepared.manifest.generation,
            changed_pages=prepared.changed_pages,
            reused_pages=prepared.reused_pages,
            committed=True,
            candidate_payload_bytes_written=getattr(self._staged_pages, "payload_bytes_written", 0),
            published_payload_bytes=prepared.published_payload_bytes,
            cleanup_errors=self._finish_commit(
                [page.page_version_id for page in prepared.page_versions],
                initial_errors=adoption_errors,
            ),
        )

    def _finish_commit(self, page_version_ids=(), *, initial_errors=()) -> tuple[str, ...]:
        errors = list(self._candidate_cleanup_errors)
        errors.extend(initial_errors)
        for page_version_id in page_version_ids:
            try:
                self.runtime.lifecycle.release_pending(page_version_id)
            except Exception as exc:
                errors.append(f"release pending Page {page_version_id}: {type(exc).__name__}: {exc}")
        if self.runtime.device_residency is not None:
            try:
                self.runtime.device_residency._discard_transaction_candidates(
                    self.transaction_id, wait=True
                )
            except Exception as exc:
                errors.append(
                    f"discard transaction candidates: {type(exc).__name__}: {exc}"
                )
        try:
            self._close()
        except Exception as exc:
            errors.append(f"close transaction: {type(exc).__name__}: {exc}")
        return tuple(errors)
