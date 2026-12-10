# 事务提交结果与候选提交元数据。

from __future__ import annotations

from dataclasses import dataclass

from ..metadata import Manifest, PageVersion, SegmentVersion


@dataclass(frozen=True)
class CommitResult:
    manifest_id: str
    generation: int
    changed_pages: int
    reused_pages: int
    committed: bool
    cleanup_errors: tuple[str, ...] = ()
    candidate_payload_bytes_written: int = 0
    published_payload_bytes: int = 0


@dataclass(frozen=True)
class PreparedCommit:
    """Candidate metadata for one commit, before any visibility change."""

    manifest: Manifest
    segment: SegmentVersion
    page_versions: tuple[PageVersion, ...]
    changed_pages: int
    reused_pages: int
    published_payload_bytes: int
    base_segment_version_id: str | None = None

    @property
    def manifest_id(self) -> str:
        return self.manifest.manifest_id
