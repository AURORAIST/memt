from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from .descriptor import MatrixDescriptor
from .region import Region


@dataclass(frozen=True, order=True)
class PageKey:
    object_id: str
    segment_id: str
    coordinate: Tuple[int, ...]

    def __post_init__(self):
        if not self.object_id or not self.segment_id:
            raise ValueError("object_id and segment_id must be non-empty")
        if not self.coordinate or any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0
            for x in self.coordinate
        ):
            raise ValueError("page coordinate must be a non-empty tuple of non-negative integers")


@dataclass(frozen=True)
class PageVersion:
    page_version_id: str
    page_key: PageKey
    content_generation: int
    valid_region: Region
    dtype: str
    content_checksum: Optional[str] = None

    def __post_init__(self):
        if not self.page_version_id:
            raise ValueError("page_version_id must be non-empty")
        if self.content_generation < 0:
            raise ValueError("content_generation must be non-negative")
        if self.valid_region.rank != len(self.page_key.coordinate):
            raise ValueError("valid_region rank must match PageKey rank")


@dataclass(frozen=True, slots=True)
class _MapNode:
    key: PageKey
    value: str
    left: Optional[_MapNode] = None
    right: Optional[_MapNode] = None


def _build_map(items, start, stop):
    if start >= stop:
        return None
    mid = (start + stop) // 2
    key, value = items[mid]
    return _MapNode(key, value, _build_map(items, start, mid),
                    _build_map(items, mid + 1, stop))


def _map_replace(node, key, value):
    if node is None:
        raise KeyError(key)
    if key == node.key:
        return node if value == node.value else _MapNode(key, value, node.left, node.right)
    if key < node.key:
        left = _map_replace(node.left, key, value)
        return node if left is node.left else _MapNode(node.key, node.value, left, node.right)
    right = _map_replace(node.right, key, value)
    return node if right is node.right else _MapNode(node.key, node.value, node.left, right)


def _map_entries(node):
    stack = []
    while stack or node is not None:
        while node is not None:
            stack.append(node)
            node = node.left
        node = stack.pop()
        yield node.key, node.value
        node = node.right


@dataclass(frozen=True, init=False, eq=False)
class PageMap:
    """Immutable balanced PageMap with path-copy replacement of existing keys.

    Geometry-changing updates rebuild the tree. The entries property preserves
    the previous flat serialization interface; internal readers can stream
    iter_entries without materializing the tuple.
    """
    _root: Optional[_MapNode]
    _size: int
    _segment_ids: frozenset

    def __init__(self, entries=()):
        items = sorted(entries, key=lambda item: item[0])
        for i, (key, value) in enumerate(items):
            if not value:
                raise ValueError("PageVersionId must be non-empty")
            if i and items[i - 1][0] == key:
                raise ValueError("PageMap contains duplicate PageKey entries")
        object.__setattr__(self, "_root", _build_map(items, 0, len(items)))
        object.__setattr__(self, "_size", len(items))
        object.__setattr__(self, "_segment_ids", frozenset(key.segment_id for key, _ in items))

    @property
    def entries(self):
        return tuple(self.iter_entries())

    def iter_entries(self):
        return _map_entries(self._root)

    @property
    def segment_ids(self):
        return self._segment_ids

    def get(self, key: PageKey) -> Optional[str]:
        node = self._root
        while node is not None:
            if key == node.key:
                return node.value
            node = node.left if key < node.key else node.right
        return None

    def require(self, key: PageKey) -> str:
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def replace_existing(self, updates: Dict[PageKey, str]) -> "PageMap":
        root = self._root
        for key, value in updates.items():
            if not value:
                raise ValueError("PageVersionId must be non-empty")
            root = _map_replace(root, key, value)
        result = object.__new__(PageMap)
        object.__setattr__(result, "_root", root)
        object.__setattr__(result, "_size", self._size)
        object.__setattr__(result, "_segment_ids", self._segment_ids)
        return result

    def with_updates(self, updates: Dict[PageKey, str]) -> "PageMap":
        if all(self.get(key) is not None for key in updates):
            return self.replace_existing(updates)
        merged = dict(self.iter_entries())
        merged.update(updates)
        return PageMap(merged.items())

    def without(self, keys: Iterable[PageKey]) -> "PageMap":
        removed = set(keys)
        return PageMap((key, value) for key, value in self.iter_entries() if key not in removed)

    def __len__(self) -> int:
        return self._size

    def __eq__(self, other):
        if not isinstance(other, PageMap):
            return NotImplemented
        return (self._root is other._root or
                (len(self) == len(other) and all(a == b for a, b in
                 zip(self.iter_entries(), other.iter_entries()))))

    def __hash__(self):
        return hash(self.entries)


@dataclass(frozen=True)
class SegmentVersion:
    segment_version_id: str
    shape: Tuple[int, ...]
    layout_epoch: int
    page_map: PageMap
    segment_id: Optional[str] = None
    descriptor: Optional[MatrixDescriptor] = None

    def __post_init__(self):
        if not self.segment_version_id:
            raise ValueError("segment_version_id must be non-empty")
        if not self.shape or any(dim < 0 for dim in self.shape):
            raise ValueError("SegmentVersion shape must be non-empty and non-negative")
        if self.layout_epoch < 0:
            raise ValueError("layout_epoch must be non-negative")

        # segment_id is the stable logical identity used by PageKey.
        # segment_version_id identifies one immutable version of that segment.
        key_segment_ids = self.page_map.segment_ids
        if self.segment_id is None:
            if len(key_segment_ids) != 1:
                raise ValueError(
                    "segment_id must be supplied when PageMap is empty or spans multiple segments"
                )
            object.__setattr__(self, "segment_id", next(iter(key_segment_ids)))
        elif not self.segment_id:
            raise ValueError("segment_id must be non-empty")

        if key_segment_ids and key_segment_ids != {self.segment_id}:
            raise ValueError("all PageMap keys must belong to SegmentVersion.segment_id")

        if self.descriptor is not None:
            if self.descriptor.shape != self.shape:
                raise ValueError("SegmentVersion shape must match its MatrixDescriptor")
            if self.descriptor.layout.layout_epoch != self.layout_epoch:
                raise ValueError("SegmentVersion layout_epoch must match its descriptor")

    def require_descriptor(self) -> MatrixDescriptor:
        if self.descriptor is None:
            raise ValueError(
                "SegmentVersion has no versioned MatrixDescriptor; "
                "this legacy metadata object cannot be used for Runtime reads"
            )
        return self.descriptor


@dataclass(frozen=True)
class Manifest:
    manifest_id: str
    object_id: str
    generation: int
    parent_manifest_id: Optional[str]
    segment_version_id: str

    def __post_init__(self):
        if not self.manifest_id or not self.object_id or not self.segment_version_id:
            raise ValueError("Manifest IDs must be non-empty")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.generation == 0 and self.parent_manifest_id is not None:
            raise ValueError("generation 0 must not have a parent")
        if self.generation > 0 and self.parent_manifest_id is None:
            raise ValueError("non-zero generation must identify its parent")
