# 持久化日志：恢复、提交根记录、删除/回收记录与 checkpoint 健康度。

from __future__ import annotations

from ...errors import ObjectNotFound, StorageFailure, TransactionConflict
from ...storage.metadata_store import ObjectRecord


class DurabilityMixin:
    """Runtime 的 durable journal 写入与恢复流程。"""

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
