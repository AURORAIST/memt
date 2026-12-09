"""Multi-object atomic publication.

A group is one immutable visibility root over a fixed set of objects. Group
members keep their own (frozen) object root for diagnostics and for the
fallback after ``GroupHandle.delete()``; reads resolve through the group root.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import GroupBoundObjectError, GroupConflict, ObjectNotFound
from ..storage.metadata_store import GroupRecord
from .transaction import Transaction


@dataclass(frozen=True)
class GroupCommitResult:
    group_id: str
    generation: int
    members: dict
    changed_pages: int
    cleanup_errors: tuple[str, ...] = ()


class GroupSnapshot:
    """One consistent read view over every member Manifest of a group."""

    def __init__(self, record: GroupRecord, snapshots):
        self.group_id = record.group_id
        self.generation = record.generation
        self._record = record
        self._snapshots = tuple(snapshots)
        self.closed = False

    def manifest_for(self, object_id: str):
        return self._record.manifest_for(object_id)

    def member_ids(self):
        return tuple(self._record.members)

    def snapshot_for(self, object_id: str):
        """Return the frozen member Snapshot so callers can read the data.

        ``manifest_for`` alone is not enough: reading a member requires a
        Snapshot owned by that object, which is exactly what the group view
        pins for the lifetime of this GroupSnapshot.
        """
        for object_id_, snapshot in zip(self._record.members, self._snapshots):
            if object_id_ == object_id:
                if self.closed:
                    raise RuntimeError("cannot use a closed GroupSnapshot")
                return snapshot
        return None

    def close(self) -> None:
        if self.closed:
            return
        for snapshot in self._snapshots:
            snapshot.close()
        self.closed = True

    def __enter__(self):
        if self.closed:
            raise RuntimeError("cannot enter a closed GroupSnapshot")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class GroupTransaction(Transaction):
    """A Transaction whose commit is staged on a Group instead of publishing."""

    def __init__(self, group: "GroupHandle", handle):
        super().__init__(group.runtime, handle)
        self.group = group
        self._prepared = None

    def _ensure_open(self, *, for_rollback=False):
        super()._ensure_open(for_rollback=for_rollback)
        if self._prepared is not None and not for_rollback:
            raise RuntimeError("GroupTransaction is already staged")

    def commit(self):
        with self.runtime._metadata_lock:
            self._ensure_open()
            if self._prepared is not None:
                raise RuntimeError("GroupTransaction is already staged on its group")
            current = self.runtime.group_store.get(self.group.group_id)
            if current.manifest_for(self.object_id) != self.base_manifest.manifest_id:
                self._close()
                raise GroupConflict(
                    f"group member {self.object_id} changed after this transaction began"
                )
            try:
                prepared = self._prepare_versions()
            except Exception:
                self._close()
                raise
            self._prepared = prepared
            self.group._stage(self)
            return None

    def rollback(self) -> None:
        """Discard this staged candidate and detach it from the Group.

        A GroupTransaction is prepared by commit() but is not published
        until GroupHandle.commit(). The inherited Transaction.rollback()
        only clears the staging buffer; it does not remove the prepared
        PageVersions/Manifest/Segment or the transaction from the Group's
        pending set. That would allow a later group commit to publish a
        transaction the caller explicitly rolled back.
        """
        with self.runtime._metadata_lock:
            self.runtime._ensure_open()
            if self._closed:
                return
            prepared = self._prepared
            if prepared is not None and not self._published:
                # Keep the transaction attached if cleanup fails so the caller
                # can retry rollback; never silently report a successful abort.
                self._discard_prepared(prepared)
                self._prepared = None
            self._close()
            try:
                self.group._transactions.remove(self)
            except ValueError:
                pass


class GroupHandle:
    """Create group transactions and publish all of them with one CAS."""

    def __init__(self, runtime, group_id: str):
        self.runtime = runtime
        self.group_id = group_id
        self._transactions = []
        self._closed = False

    def _ensure_open(self):
        self.runtime._ensure_open()
        if self._closed:
            raise RuntimeError("GroupHandle is closed")
        self.runtime.group_store.get(self.group_id)

    def _stage(self, transaction: GroupTransaction) -> None:
        self._transactions.append(transaction)

    def transaction(self, handle) -> GroupTransaction:
        self._ensure_open()
        if getattr(handle, "_runtime", None) is not self.runtime:
            raise ValueError("handle must belong to the group Runtime")
        record = self.runtime.object_store.get(handle.object_id)
        if record.group_id != self.group_id:
            raise GroupBoundObjectError(
                f"object {handle.object_id} is not a member of group {self.group_id}"
            )
        return GroupTransaction(self, handle)

    def _abort_staged(self) -> None:
        for transaction in tuple(self._transactions):
            transaction.rollback()

    def commit(self) -> GroupCommitResult:
        runtime = self.runtime
        with runtime._metadata_lock:
            self._ensure_open()
            if not self._transactions:
                current = runtime.group_store.get(self.group_id)
                return GroupCommitResult(
                    group_id=self.group_id,
                    generation=current.generation,
                    members=dict(current.members),
                    changed_pages=0,
                )
            if any(tx._published for tx in self._transactions):
                raise RuntimeError("Group has pending cleanup; rollback to release resources only")
            current = runtime.group_store.get(self.group_id)
            seen = set()
            try:
                for transaction in self._transactions:
                    if transaction.object_id in seen:
                        raise GroupConflict(
                            f"object {transaction.object_id} was written twice in one group commit"
                        )
                    seen.add(transaction.object_id)
                    if (
                        current.manifest_for(transaction.object_id)
                        != transaction.base_manifest.manifest_id
                    ):
                        raise GroupConflict(
                            f"group member {transaction.object_id} changed before commit"
                        )
            except GroupConflict:
                self._abort_staged()
                raise

            members = dict(current.members)
            prepared_items = []
            for transaction in self._transactions:
                prepared = transaction._prepared
                members[transaction.object_id] = prepared.manifest_id
                prepared_items.append((transaction, prepared))

            new_record = GroupRecord(
                group_id=self.group_id,
                generation=current.generation + 1,
                parent_group_id=self.group_id,
                members=members,
            )
            journal_committed = False
            try:
                if runtime._durability is not None and prepared_items:
                    runtime._durability.record(
                        runtime.disk_store,
                        pages=[
                            page
                            for _, prepared in prepared_items
                            for page in prepared.page_versions
                        ],
                        segments=[prepared.segment for _, prepared in prepared_items],
                        manifests=[prepared.manifest for _, prepared in prepared_items],
                        groups=(new_record,),
                    )
                    journal_committed = True
                # The member baselines were validated above, still under the
                # metadata lock, so this publish only fails if the group root
                # moved for a reason no other writer can cause.
                if not runtime.group_store.compare_and_swap(
                    self.group_id, current.generation, new_record
                ):
                    if runtime._durability is None:
                        raise GroupConflict("group root changed before publish")
                    raise runtime._fail_closed_after_journal(
                        f"group {self.group_id}"
                    )
            except BaseException as error:
                uncertain = journal_committed or runtime._durability_crashed()
                if uncertain:
                    runtime._durability.crashed = True
                    for transaction, prepared in prepared_items:
                        transaction._published = True
                        transaction._prepared = None
                        transaction._release_pending_best_effort(prepared.page_versions)
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note("Group journal decision may be durable; reopen before retrying")
                try:
                    self._abort_staged()
                except BaseException as cleanup:
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note(f"Group cleanup remains incomplete: {cleanup}")
                raise

            # Mark every member non-abortable before any cleanup can fail.
            for transaction, prepared in prepared_items:
                transaction._published = True
                transaction._prepared = None
            errors = []
            checkpoint_error = runtime._maybe_durable_checkpoint()
            if checkpoint_error is not None:
                errors.append(f"post-publication checkpoint: {checkpoint_error}")
            changed_pages = 0
            for transaction, prepared in prepared_items:
                changed_pages += prepared.changed_pages
                errors.extend(
                    transaction._finish_commit(
                        [page.page_version_id for page in prepared.page_versions]
                    )
                )
                if transaction._closed:
                    self._transactions.remove(transaction)
            return GroupCommitResult(
                group_id=self.group_id,
                generation=new_record.generation,
                members=dict(members),
                changed_pages=changed_pages,
                cleanup_errors=tuple(errors),
            )

    def rollback(self) -> None:
        with self.runtime._metadata_lock:
            self._ensure_open()
            self._abort_staged()

    def snapshot(self) -> GroupSnapshot:
        runtime = self.runtime
        with runtime._metadata_lock:
            self._ensure_open()
            record = runtime.group_store.get(self.group_id)
            snapshots = []
            for object_id, manifest_id in record.members.items():
                manifest = runtime.manifest_store.get_manifest(manifest_id)
                snapshots.append(
                    runtime.snapshot_manager.open(
                        object_id, manifest_id, manifest.generation
                    )
                )
            return GroupSnapshot(record, snapshots)

    def delete(self):
        """Remove the group root; members fall back to their frozen object roots."""
        runtime = self.runtime
        with runtime._metadata_lock:
            self._ensure_open()
            record = runtime.group_store.get(self.group_id)
            if runtime._durability is not None:
                # Journal the removal before touching memory: a failed append
                # must not leave the live Runtime missing a group that a restart
                # would resurrect.
                runtime._durability.record(
                    runtime.disk_store,
                    deleted_group_ids=(self.group_id,),
                    fsync_data=False,
                )
            runtime.group_store.delete(self.group_id)
            for object_id in record.members:
                try:
                    runtime.object_store.bind_group(object_id, None)
                except ObjectNotFound:
                    # Deleted members no longer need unbinding.
                    continue
            self._closed = True
            return runtime.collect_garbage()

    def describe(self) -> dict:
        self._ensure_open()
        record = self.runtime.group_store.get(self.group_id)
        return {
            "group_id": record.group_id,
            "generation": record.generation,
            "members": dict(record.members),
        }

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
