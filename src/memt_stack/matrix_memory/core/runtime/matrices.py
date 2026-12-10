# 矩阵对象、分组绑定与租户配额：创建、删除、打开及组内根解析。

from __future__ import annotations

from uuid import uuid4

import numpy as np

from ...errors import (
    DataCorruption,
    GroupBoundObjectError,
    ObjectNotFound,
)
from ...storage.metadata_store import GroupRecord, ObjectRecord
from ...storage.storage import content_checksum
from ..descriptor import MatrixDescriptor
from ..metadata import Manifest, PageMap, PageVersion, SegmentVersion
from ..page_resolver import PageResolver
from .handle import MemoryHandle


class MatrixMixin:
    """Runtime 的对象/分组生命周期与 backing 租户配置。"""

    # -- groups ----------------------------------------------------------- #

    def begin_group(self, handles):
        """Create one visibility root over a fixed set of existing objects."""
        from ..group import GroupHandle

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
        from ..group import GroupHandle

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
            from ..managed import create_matrix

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
        from ..managed import create_grouped_matrices as _create_grouped_matrices

        with self._execution_lock:
            return _create_grouped_matrices(self, items)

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
