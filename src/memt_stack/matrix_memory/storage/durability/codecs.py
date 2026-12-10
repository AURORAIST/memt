# 日志/检查点 JSON 编解码：稳定规范化与各元数据 body 转换。

from __future__ import annotations

import json
from hashlib import sha256

from ...core.descriptor import LayoutDescriptor, MatrixDescriptor
from ...core.metadata import Manifest, PageKey, PageMap, PageVersion, SegmentVersion
from ...core.region import Region
from ...errors import DataCorruption
from ..metadata_store import GroupRecord, ObjectRecord


def _canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _record_crc(seq: int, record_type: str, body: dict) -> str:
    return sha256(_canonical({"seq": seq, "type": record_type, "body": body})).hexdigest()


def _region_to_json(region: Region) -> dict:
    return {"starts": list(region.starts), "stops": list(region.stops)}


def _region_from_json(payload: dict) -> Region:
    return Region(tuple(payload["starts"]), tuple(payload["stops"]))


def _descriptor_to_json(descriptor: MatrixDescriptor) -> dict:
    return {
        "dtype": descriptor.dtype,
        "shape": list(descriptor.shape),
        "page_shape": list(descriptor.page_shape),
        "layout": {
            "layout_id": descriptor.layout.layout_id,
            "axis_order": list(descriptor.layout.axis_order),
            "layout_epoch": descriptor.layout.layout_epoch,
        },
    }


def _descriptor_from_json(payload: dict) -> MatrixDescriptor:
    layout = payload["layout"]
    return MatrixDescriptor(
        payload["dtype"],
        tuple(payload["shape"]),
        tuple(payload["page_shape"]),
        LayoutDescriptor(
            layout["layout_id"],
            tuple(layout["axis_order"]),
            int(layout["layout_epoch"]),
        ),
    )


def _key_to_json(key: PageKey) -> dict:
    return {
        "object_id": key.object_id,
        "segment_id": key.segment_id,
        "coordinate": list(key.coordinate),
    }


def _key_from_json(payload: dict) -> PageKey:
    return PageKey(
        payload["object_id"], payload["segment_id"], tuple(payload["coordinate"])
    )


def page_body(page_version: PageVersion, storage: dict) -> dict:
    return {
        "page_version_id": page_version.page_version_id,
        "page_key": _key_to_json(page_version.page_key),
        "content_generation": page_version.content_generation,
        "valid_region": _region_to_json(page_version.valid_region),
        "dtype": page_version.dtype,
        "content_checksum": page_version.content_checksum,
        "storage": storage,
    }


def _page_from_json(payload: dict):
    page_version = PageVersion(
        page_version_id=payload["page_version_id"],
        page_key=_key_from_json(payload["page_key"]),
        content_generation=int(payload["content_generation"]),
        valid_region=_region_from_json(payload["valid_region"]),
        dtype=payload["dtype"],
        content_checksum=payload["content_checksum"],
    )
    return page_version, payload["storage"]


def segment_body(segment: SegmentVersion) -> dict:
    return {
        "segment_version_id": segment.segment_version_id,
        "shape": list(segment.shape),
        "layout_epoch": segment.layout_epoch,
        "segment_id": segment.segment_id,
        "descriptor": _descriptor_to_json(segment.require_descriptor()),
        "page_map": [
            [_key_to_json(key), version_id] for key, version_id in segment.page_map.entries
        ],
    }


def _segment_delta_body(segment, base_id, pages):
    return {
        "segment_version_id": segment.segment_version_id,
        "base_segment_version_id": base_id,
        "updates": [[_key_to_json(page.page_key), page.page_version_id]
                    for page in pages if page.page_key.segment_id == segment.segment_id],
    }


def _segment_from_delta(payload, segments, pages):
    try:
        base = segments[payload["base_segment_version_id"]]
        version_id = payload["segment_version_id"]
        if version_id in segments:
            raise ValueError("duplicate segment version")
        updates = {}
        for raw_key, page_id in payload["updates"]:
            key = _key_from_json(raw_key)
            page = pages[page_id][0]
            if key in updates or page.page_key != key:
                raise ValueError("invalid delta page identity")
            if page.valid_region != base.require_descriptor().page_valid_region(key.coordinate):
                raise ValueError("invalid delta page geometry")
            if page.dtype != base.require_descriptor().dtype:
                raise ValueError("invalid delta page dtype")
            updates[key] = page_id
        return SegmentVersion(
            segment_version_id=version_id, shape=base.shape,
            layout_epoch=base.layout_epoch, segment_id=base.segment_id,
            descriptor=base.require_descriptor(),
            page_map=base.page_map.replace_existing(updates),
        )
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        raise DataCorruption("invalid segment delta") from exc


def _segment_from_json(payload: dict) -> SegmentVersion:
    return SegmentVersion(
        segment_version_id=payload["segment_version_id"],
        shape=tuple(payload["shape"]),
        layout_epoch=int(payload["layout_epoch"]),
        page_map=PageMap(
            tuple((_key_from_json(key), version_id) for key, version_id in payload["page_map"])
        ),
        segment_id=payload["segment_id"],
        descriptor=_descriptor_from_json(payload["descriptor"]),
    )


def manifest_body(manifest: Manifest) -> dict:
    return {
        "manifest_id": manifest.manifest_id,
        "object_id": manifest.object_id,
        "generation": manifest.generation,
        "parent_manifest_id": manifest.parent_manifest_id,
        "segment_version_id": manifest.segment_version_id,
    }


def _manifest_from_json(payload: dict) -> Manifest:
    return Manifest(
        manifest_id=payload["manifest_id"],
        object_id=payload["object_id"],
        generation=int(payload["generation"]),
        parent_manifest_id=payload["parent_manifest_id"],
        segment_version_id=payload["segment_version_id"],
    )


def object_body(record: ObjectRecord) -> dict:
    return {
        "object_id": record.object_id,
        "manifest_id": record.published_manifest_id,
        "group_id": record.group_id,
    }


def group_body(record: GroupRecord, *, deleted: bool = False) -> dict:
    return {
        "group_id": record.group_id,
        "generation": record.generation,
        "parent_group_id": record.parent_group_id,
        "members": dict(record.members),
        "deleted": deleted,
    }


def _group_from_json(payload: dict) -> GroupRecord:
    return GroupRecord(
        group_id=payload["group_id"],
        generation=int(payload["generation"]),
        parent_group_id=payload["parent_group_id"],
        members=dict(payload["members"]),
    )
