"""Optional logical successor read coverage; never a lease or future version ID."""
from dataclasses import dataclass

from ...core.descriptor import MatrixDescriptor
from ...core.region import Region


@dataclass(frozen=True)
class SuccessorHint:
    """Trusted adapter declaration about one known immediate successor.

    Regions refer to the producer's target logical layout. An absent or
    invalidated hint must not affect computation or publication.
    """
    runtime_id: str
    object_id: str
    base_manifest_id: str
    target: MatrixDescriptor
    regions: tuple[Region, ...]

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in
                   (self.runtime_id, self.object_id, self.base_manifest_id)):
            raise ValueError("successor hint requires producer identity")
        if not isinstance(self.target, MatrixDescriptor):
            raise TypeError("target must be MatrixDescriptor")
        regions = tuple(Region(tuple(r.starts), tuple(r.stops)) for r in self.regions)
        for region in regions:
            region.validate_within(self.target.shape)
            if region.is_empty:
                raise ValueError("empty successor read region")
        object.__setattr__(self, "regions", regions)

    @classmethod
    def for_update(cls, bound, regions):
        bound._validate()
        runtime_id, object_id, manifest_id, _ = bound.identity
        return cls(runtime_id, object_id, manifest_id,
                   bound.geometry.spec.target, tuple(regions))

    def matches(self, tx, target):
        snap = tx.base_snapshot
        return (not snap.closed and self.runtime_id == snap.runtime_id
                and self.object_id == tx.object_id
                and self.base_manifest_id == snap.manifest_id
                and self.target == target)

    def prefers(self, coordinate):
        page = self.target.page_valid_region(coordinate)
        return any(all(max(a, c) < min(b, d) for a, b, c, d in
                       zip(page.starts, page.stops, r.starts, r.stops))
                   for r in self.regions)

    def bind_published(self, handle, snapshot, commit_result):
        """Return actual successor binding only for this immediate publication.

        This verifies identity and geometry, not future algorithm semantics.
        The caller still owns the Snapshot and must compile actual reads.
        """
        if (snapshot.closed or snapshot.runtime_id != self.runtime_id
                or snapshot.object_id != self.object_id
                or snapshot.manifest_id != commit_result.manifest_id
                or snapshot.generation != commit_result.generation
                or not commit_result.committed):
            return None
        runtime = handle._runtime
        with runtime._metadata_lock:
            if handle.descriptor(snapshot) != self.target:
                return None
            manifest = runtime.manifest_store.get_manifest(snapshot.manifest_id)
            if manifest.parent_manifest_id != self.base_manifest_id:
                return None
        return snapshot
