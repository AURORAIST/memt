from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from types import MappingProxyType
from typing import Dict, Mapping, Optional

from ..core.metadata import Manifest, PageVersion, SegmentVersion
from ..errors import (
    GroupNotFound,
    ManifestNotFound,
    ObjectNotFound,
    PageVersionNotFound,
)


@dataclass(frozen=True)
class ObjectRecord:
    object_id: str
    published_manifest_id: str
    group_id: Optional[str] = None


@dataclass(frozen=True)
class GroupRecord:
    """One immutable visibility root for a fixed set of member objects."""

    group_id: str
    generation: int
    parent_group_id: Optional[str]
    members: Mapping[str, str]

    def __post_init__(self):
        if not self.group_id:
            raise ValueError("group_id must be non-empty")
        if not isinstance(self.generation, int) or isinstance(self.generation, bool):
            raise ValueError("generation must be an integer")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.generation == 0 and self.parent_group_id is not None:
            raise ValueError("generation 0 must not have a parent")
        if self.generation > 0 and not self.parent_group_id:
            raise ValueError("non-zero generation must identify its parent")
        members = dict(self.members)
        if any(not object_id or not manifest_id for object_id, manifest_id in members.items()):
            raise ValueError("group members must map object ids to manifest ids")
        # A frozen dataclass with a mutable dict would still let a caller edit
        # the group root in place and bypass Compare-And-Swap entirely.
        object.__setattr__(self, "members", MappingProxyType(members))

    def manifest_for(self, object_id: str) -> Optional[str]:
        return self.members.get(object_id)


class PageVersionStore:
    def __init__(self):
        self._items: Dict[str, PageVersion] = {}

    def put(self, page_version: PageVersion) -> None:
        if page_version.page_version_id in self._items:
            raise ValueError(f"duplicate PageVersion id: {page_version.page_version_id}")
        self._items[page_version.page_version_id] = page_version

    def get(self, page_version_id: str) -> PageVersion:
        try:
            return self._items[page_version_id]
        except KeyError as exc:
            raise PageVersionNotFound(page_version_id) from exc

    def delete(self, page_version_id: str) -> None:
        self._items.pop(page_version_id, None)

    def count(self) -> int:
        return len(self._items)

    def all(self):
        return tuple(self._items.values())

    def ids(self):
        return tuple(self._items.keys())


class ManifestStore:
    def __init__(self):
        self._manifests: Dict[str, Manifest] = {}
        self._segments: Dict[str, SegmentVersion] = {}
        # Incoming edges from registered roots and unique parent nodes.
        self._map_refs: Dict[int, int] = {}

    def put_segment(self, segment: SegmentVersion) -> None:
        if segment.segment_version_id in self._segments:
            raise ValueError(f"duplicate SegmentVersion id: {segment.segment_version_id}")
        self._retain_map_node(segment.page_map._root)
        self._segments[segment.segment_version_id] = segment

    def _retain_map_node(self, node):
        if node is None:
            return
        key = id(node)
        count = self._map_refs.get(key, 0)
        self._map_refs[key] = count + 1
        if count == 0:
            self._retain_map_node(node.left)
            self._retain_map_node(node.right)

    def _release_map_node(self, node):
        if node is None:
            return
        key = id(node)
        count = self._map_refs[key]
        if count > 1:
            self._map_refs[key] = count - 1
            return
        del self._map_refs[key]
        self._release_map_node(node.left)
        self._release_map_node(node.right)

    def page_map_node_count(self) -> int:
        """Unique physical nodes reachable from registered SegmentVersions."""
        return len(self._map_refs)

    def put_manifest(self, manifest: Manifest) -> None:
        if manifest.manifest_id in self._manifests:
            raise ValueError(f"duplicate Manifest id: {manifest.manifest_id}")
        if manifest.segment_version_id not in self._segments:
            raise ValueError("Manifest references an unknown SegmentVersion")
        self._manifests[manifest.manifest_id] = manifest

    def get_manifest(self, manifest_id: str) -> Manifest:
        try:
            return self._manifests[manifest_id]
        except KeyError as exc:
            raise ManifestNotFound(manifest_id) from exc

    def get_segment(self, segment_version_id: str) -> SegmentVersion:
        try:
            return self._segments[segment_version_id]
        except KeyError as exc:
            raise ManifestNotFound(f"SegmentVersion {segment_version_id}") from exc

    def delete_manifest(self, manifest_id: str) -> None:
        self._manifests.pop(manifest_id, None)

    def delete_segment(self, segment_version_id: str) -> None:
        segment = self._segments.pop(segment_version_id, None)
        if segment is not None:
            self._release_map_node(segment.page_map._root)

    def segment_count(self) -> int:
        return len(self._segments)

    def manifest_count(self) -> int:
        return len(self._manifests)

    def all_manifests(self):
        return tuple(self._manifests.values())

    def all_segments(self):
        return tuple(self._segments.values())


class ObjectStore:
    def __init__(self):
        self._objects: Dict[str, ObjectRecord] = {}
        self._lock = RLock()

    def create(self, record: ObjectRecord) -> None:
        with self._lock:
            if record.object_id in self._objects:
                raise ValueError(f"duplicate object id: {record.object_id}")
            self._objects[record.object_id] = record

    def get(self, object_id: str) -> ObjectRecord:
        try:
            return self._objects[object_id]
        except KeyError as exc:
            raise ObjectNotFound(object_id) from exc

    def compare_and_swap_root(
        self, object_id: str, expected_manifest_id: str, new_manifest_id: str
    ) -> bool:
        """Internal primitive reserved for the transaction stage."""
        with self._lock:
            current = self.get(object_id)
            if current.published_manifest_id != expected_manifest_id:
                return False
            self._objects[object_id] = replace(
                current, published_manifest_id=new_manifest_id
            )
            return True

    def delete(self, object_id: str) -> None:
        with self._lock:
            if object_id not in self._objects:
                raise ObjectNotFound(object_id)
            del self._objects[object_id]

    def bind_group(self, object_id: str, group_id: Optional[str]) -> ObjectRecord:
        """Attach or detach an object from a group root without touching data."""
        with self._lock:
            current = self.get(object_id)
            updated = replace(current, group_id=group_id)
            self._objects[object_id] = updated
            return updated

    def count(self) -> int:
        with self._lock:
            return len(self._objects)

    def all(self):
        with self._lock:
            return tuple(self._objects.values())


class GroupStore:
    """Immutable GroupRecord versions keyed by a stable group id."""

    def __init__(self):
        self._groups: Dict[str, GroupRecord] = {}
        self._lock = RLock()

    def put(self, record: GroupRecord) -> None:
        with self._lock:
            if record.group_id in self._groups:
                raise ValueError(f"duplicate group id: {record.group_id}")
            self._groups[record.group_id] = record

    def get(self, group_id: str) -> GroupRecord:
        try:
            return self._groups[group_id]
        except KeyError as exc:
            raise GroupNotFound(group_id) from exc

    def compare_and_swap(
        self, group_id: str, expected_generation: int, new_record: GroupRecord
    ) -> bool:
        if new_record.group_id != group_id:
            raise ValueError("new GroupRecord belongs to another group id")
        with self._lock:
            current = self._groups.get(group_id)
            if current is None or current.generation != expected_generation:
                return False
            self._groups[group_id] = new_record
            return True

    def delete(self, group_id: str) -> None:
        with self._lock:
            if group_id not in self._groups:
                raise GroupNotFound(group_id)
            del self._groups[group_id]

    def count(self) -> int:
        with self._lock:
            return len(self._groups)

    def all(self):
        with self._lock:
            return tuple(self._groups.values())
