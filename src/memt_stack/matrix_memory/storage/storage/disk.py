# 文件后备层：不可变 Page 的 pack/独立文件写入、读取、配额与压缩。

from __future__ import annotations

import os
from collections import OrderedDict
from hashlib import sha256
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic_ns
from typing import Dict
from uuid import uuid4

import numpy as np

from ...core.metadata import PageVersion
from ...core.region import Region
from ...errors import DataCorruption, DataUnavailable, ResourceBudgetExceeded
from .common import _fsync_directory, content_checksum
from .packs import (
    PackExtent,
    PayloadReservation,
    _ClosedWriter,
    _PagePack,
)
from .replicas import Replica, ReplicaCatalog


class DiskStore:
    """File-backed immutable page tier used as the complete backing store.

    The default directory is temporary and is removed when Runtime closes.
    This models a slower backing tier for the reference implementation; it is
    not a crash-durable metadata database.
    """

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        capacity_bytes=None,
        pages_directory: str | Path | None = None,
        packs_directory: str | Path | None = None,
        durable: bool = False,
        resource_ledger=None,
    ):
        self._temporary_directory = None
        if directory is None and pages_directory is None:
            self._temporary_directory = TemporaryDirectory(prefix="gmmr-pages-")
            self.directory = Path(self._temporary_directory.name)
        else:
            self.directory = Path(directory) if directory is not None else Path(pages_directory).parent
            self.directory.mkdir(parents=True, exist_ok=True)
        self.pages_directory = (
            Path(pages_directory) if pages_directory is not None else self.directory
        )
        self.packs_directory = (
            Path(packs_directory) if packs_directory is not None else self.directory
        )
        self.pages_directory.mkdir(parents=True, exist_ok=True)
        self.packs_directory.mkdir(parents=True, exist_ok=True)
        self.durable = bool(durable)
        self._resource_ledger = resource_ledger
        self._resource_ledger_errors = 0
        self.catalog = ReplicaCatalog()
        self._paths: Dict[str, Path] = {}
        self._extents = {}
        self._packs = {}
        self._pack_bytes = 0
        self._reservation_store_id = object()
        self._payload_reservations = {}
        self._reserved_payload_bytes = 0
        self._capacity_uncertain = False
        self._capacity_bytes = capacity_bytes
        self._tenant_limits = None
        self._backing_authority = None
        self._uncertain_backing_tickets = []
        self._pack_lock = RLock()
        self._reader_order: "OrderedDict[Path, None]" = OrderedDict()
        self._reader_limit = 256
        self.pack_reader_opens = 0
        self.candidate_payload_bytes_written = 0
        self.adopted_payload_bytes = 0
        # Called with ``[(page_version_id, storage_info)]`` after a pack rewrite
        # is durable and before the source pack is deleted, so a journal never
        # points at a removed file.
        self.extent_recorder = None
        self.packs_compacted = 0
        self.compaction_bytes_reclaimed = 0
        self.compaction_skipped_count = 0
        self._closed = False

    def set_resource_ledger(self, ledger) -> None:
        if ledger is None or not callable(getattr(ledger, "record", None)):
            raise TypeError("ledger must provide record(event_type, **fields)")
        if self._resource_ledger is not None and self._resource_ledger is not ledger:
            raise ValueError("a different resource ledger is already attached")
        self._resource_ledger = ledger

    def _record_resource_event(self, event_type, **fields):
        if self._resource_ledger is None:
            return
        try:
            self._resource_ledger.record(event_type, **fields)
        except Exception:
            self._resource_ledger_errors += 1

    @staticmethod
    def _filename(page_version_id: str) -> str:
        return sha256(page_version_id.encode("utf-8")).hexdigest() + ".page"

    def configure_tenants(self, limits, *, authority=None):
        """Install hard managed-payload limits on an empty temporary store."""
        with self._pack_lock:
            if (self.durable or self._closed or self._capacity_uncertain
                    or self._tenant_limits is not None or self._packs or self._paths):
                raise ValueError("tenant backing requires a pristine temporary store")
            self._tenant_limits = dict(limits)
            self._backing_authority = authority

    def _admit_backing(self, pack, nbytes):
        if self._backing_authority is None or not nbytes:
            return None
        ticket = self._backing_authority.admit_backing(pack.tenant_id, "ssd", nbytes)
        if ticket is None:
            raise ResourceBudgetExceeded("U2 tenant SSD entitlement exceeded")
        pack.backing_tickets.append(ticket)
        return ticket

    def _return_backing(self, pack, ticket, nbytes=None):
        if ticket is None:
            return
        self._backing_authority.return_backing(ticket, nbytes)
        if ticket.released:
            pack.backing_tickets.remove(ticket)

    def _return_pack_backing(self, pack):
        for ticket in tuple(pack.backing_tickets):
            self._return_backing(pack, ticket)

    def tenant_usage(self):
        with self._pack_lock:
            if self._tenant_limits is None:
                return None
            usage = {tenant: dict(used_bytes=0, reserved_bytes=0, limit_bytes=limit)
                     for tenant, limit in self._tenant_limits.items()}
            for path, pack in self._packs.items():
                row = usage[pack.tenant_id]
                row["used_bytes"] += pack.size
                row["reserved_bytes"] += self._payload_reservations.get(path, (None, 0))[1]
            return usage

    def tenant_for_page(self, page_version_id):
        with self._pack_lock:
            extent = self._extents.get(page_version_id)
            return None if extent is None else extent.pack.tenant_id

    def _check_tenant_growth_locked(self, tenant_id, length):
        if self._tenant_limits is None:
            return
        if tenant_id not in self._tenant_limits:
            raise ValueError("registered backing tenant required")
        row = self.tenant_usage()[tenant_id]
        if row["used_bytes"] + row["reserved_bytes"] + length > row["limit_bytes"]:
            raise ResourceBudgetExceeded("tenant SSD payload quota exceeded")

    def new_pack(self, *, tenant_id=None):
        with self._pack_lock:
            if self._closed or self._capacity_uncertain:
                raise RuntimeError("DiskStore capacity is unavailable")
            self._check_tenant_growth_locked(tenant_id, 0)
            path = self.packs_directory / f"{uuid4().hex}.pack"
            pack = _PagePack(path, path.open("x+b", buffering=0), tenant_id=tenant_id)
            self._packs[path] = pack
            return pack

    @property
    def reserved_payload_bytes(self):
        with self._pack_lock:
            return self._reserved_payload_bytes

    def _check_payload_growth_locked(self, length):
        if self._closed or self._capacity_uncertain:
            raise RuntimeError("DiskStore capacity is unavailable")
        if (self._capacity_bytes is not None
                and self.used_bytes + self._reserved_payload_bytes + length > self._capacity_bytes):
            raise ResourceBudgetExceeded("payload exceeds uncommitted storage budget")

    def reserve_payload(self, pack, transaction_id: str, upper_bytes: int):
        """Reserve additional payload bytes atomically for an open owned pack."""
        if type(upper_bytes) is not int or upper_bytes < 0:
            raise ValueError("upper_bytes must be a nonnegative integer")
        if not isinstance(transaction_id, str) or not transaction_id:
            raise ValueError("transaction identity is required")
        with self._pack_lock:
            if (self._packs.get(pack.path) is not pack or not pack.owned
                    or pack.writer.closed or pack.path in self._payload_reservations):
                raise ValueError("pack is not eligible for a payload reservation")
            self._check_payload_growth_locked(upper_bytes)
            self._check_tenant_growth_locked(pack.tenant_id, upper_bytes)
            pack.reservation_ticket = self._admit_backing(pack, upper_bytes)
            token = PayloadReservation(transaction_id, self._reservation_store_id, pack.path)
            self._payload_reservations[pack.path] = (token, upper_bytes)
            self._reserved_payload_bytes += upper_bytes
            return token

    def _release_pack_reservation_locked(self, pack):
        entry = self._payload_reservations.get(pack.path)
        if entry is not None:
            if entry[1]:
                self._return_backing(pack, pack.reservation_ticket, entry[1])
            pack.reservation_ticket = None
            del self._payload_reservations[pack.path]
            self._reserved_payload_bytes -= entry[1]

    def release_payload(self, reservation):
        """Return unconsumed bytes; repeated release of the same token is harmless."""
        with self._pack_lock:
            if (not isinstance(reservation, PayloadReservation)
                    or reservation._store_id is not self._reservation_store_id):
                raise ValueError("foreign payload reservation")
            entry = self._payload_reservations.get(reservation._pack_path)
            if entry is None or entry[0] is not reservation:
                return 0
            self._release_pack_reservation_locked(self._packs[reservation._pack_path])
            return entry[1]

    def append_to_pack(self, pack, array, *, reservation=None):
        write_started_ns = monotonic_ns()
        array = np.ascontiguousarray(array)
        checksum = content_checksum(array)
        length = int(array.nbytes)
        with self._pack_lock:
            if self._packs.get(pack.path) is not pack or not pack.owned or pack.writer.closed:
                raise RuntimeError("page pack is sealed or foreign")
            entry = self._payload_reservations.get(pack.path)
            ticket = None
            if entry is None:
                if reservation is not None:
                    raise ValueError("inactive payload reservation")
                self._check_payload_growth_locked(length)
                self._check_tenant_growth_locked(pack.tenant_id, length)
                ticket = self._admit_backing(pack, length)
            else:
                if reservation is not entry[0]:
                    raise ValueError("pack requires its own payload reservation")
                self._check_payload_growth_locked(0)
                if length > entry[1]:
                    raise ResourceBudgetExceeded("candidate exceeds its payload reservation")
            offset = pack.size
            try:
                written = pack.writer.write(memoryview(array).cast("B"))
                if written != length:
                    raise OSError(f"short write in page pack: {written} of {length} bytes")
            except BaseException:
                try:
                    pack.writer.seek(offset)
                    pack.writer.truncate()
                    if pack.path.stat().st_size != offset:
                        raise OSError("could not verify truncated pack size")
                except BaseException:
                    self._capacity_uncertain = True
                    if self._backing_authority is not None:
                        self._backing_authority.freeze_backing()
                    raise
                self._return_backing(pack, ticket)
                raise
            if entry is not None:
                self._payload_reservations[pack.path] = (entry[0], entry[1] - length)
                self._reserved_payload_bytes -= length
            pack.size += length
            if pack.reader is not None:
                # A staging pack can be appended after a reader was opened;
                # keep the cached extent bound in sync instead of re-statting.
                pack.reader.size = pack.size
            self._pack_bytes += length
            self.candidate_payload_bytes_written += length
            self._record_resource_event(
                "ssd_write",
                resource_id=pack.path.stem,
                source_tier="host",
                destination_tier="ssd",
                bytes=length,
                start_ns=write_started_ns,
                end_ns=monotonic_ns(),
                status="completed",
                metadata={
                    "pack_id": pack.path.stem,
                    "offset": offset,
                    "tenant_id": pack.tenant_id,
                    "byte_semantics": "logical_pack_payload",
                    "timing_scope": "append_operation",
                },
            )
            return PackExtent(pack, offset, length, tuple(array.shape), array.dtype.name, checksum)

    def seal_pack(self, pack):
        with self._pack_lock:
            if self.durable and not getattr(pack.writer, "closed", True):
                # ``flush_durable`` only covers open writers, so a sealed pack
                # would reach the journal without its payload ever being fsynced.
                pack.writer.flush()
                os.fsync(pack.writer.fileno())
            pack.writer.close()
            if self.durable:
                # The journal may reference this pack immediately after seal.
                # Persist the directory entry as well as the payload bytes.
                _fsync_directory(self.packs_directory)
            self._release_pack_reservation_locked(pack)

    def release_pack(self, pack):
        with self._pack_lock:
            self.seal_pack(pack)
            pack.owned = False
            self._reclaim_pack(pack)

    def abort_pack(self, pack):
        """Discard an unpublished candidate pack without requiring a successful seal.

        Rollback must remain possible when sealing/fsync itself is the failed
        operation. Candidate extents are removed before this method is called.
        """
        with self._pack_lock:
            if self._packs.get(pack.path) is not pack:
                return
            if pack.published_refs:
                raise RuntimeError("cannot abort a pack with adopted Page extents")
            pack.owned = False
            pack.readable = False
            writer = pack.writer
            if not getattr(writer, "closed", True):
                writer.close()
            pack.close_reader()
            with self._pack_lock:
                self._reader_order.pop(pack.path, None)
            pack.path.unlink(missing_ok=True)
            self._release_pack_reservation_locked(pack)
            self._return_pack_backing(pack)
            del self._packs[pack.path]
            self._pack_bytes -= pack.size

    def _reclaim_pack(self, pack):
        if not pack.owned and pack.published_refs == 0 and pack.path in self._packs:
            # Mark first so a racing reader cannot reopen between close and
            # unlink; Windows refuses to delete a file with an open handle.
            pack.readable = False
            pack.close_reader()
            with self._pack_lock:
                self._reader_order.pop(pack.path, None)
            pack.path.unlink(missing_ok=True)
            self._return_pack_backing(pack)
            del self._packs[pack.path]
            self._pack_bytes -= pack.size

    def adopt_extent(self, page_version, extent):
        with self._pack_lock:
            pack = extent.pack
            if self._closed or self._packs.get(pack.path) is not pack or not pack.writer.closed:
                raise RuntimeError("publish requires a sealed page pack")
            if (extent.shape != page_version.valid_region.shape or extent.dtype != page_version.dtype
                    or extent.checksum != page_version.content_checksum
                    or extent.offset + extent.length > pack.size):
                raise DataCorruption("PageVersion does not match its candidate extent")
            replica = Replica(
                f"replica-{uuid4().hex}", page_version.page_version_id, "SSD",
                pack.path.stem, extent.offset, extent.length,
            )
            self.catalog.add(replica)
            self._extents[page_version.page_version_id] = extent
            pack.published_refs += 1
            self.adopted_payload_bytes += extent.length

    def _note_reader_use(self, pack: _PagePack) -> None:
        """Track reader LRU and close handles beyond the descriptor budget.

        Readers are pure caches: closing one only costs a reopen on the next
        read, so the cap protects the process from fd exhaustion on long runs
        with many live packs.
        """
        victims = []
        with self._pack_lock:
            self._reader_order[pack.path] = None
            self._reader_order.move_to_end(pack.path)
            while len(self._reader_order) > self._reader_limit:
                path, _ = self._reader_order.popitem(last=False)
                other = self._packs.get(path)
                if other is not None and other is not pack:
                    victims.append(other)
        for victim in victims:
            victim.close_reader()

    @staticmethod
    def _file_token(path):
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size

    @staticmethod
    def read_extent(extent, *, verification=None, page_version_id=None, token=None):
        reader = extent.pack.open_reader()
        with reader.lease() as leased:
            if extent.offset < 0 or extent.offset + extent.length > leased.size:
                raise DataCorruption(
                    "candidate extent is truncated or corrupt "
                    f"(offset={extent.offset}, length={extent.length}, "
                    f"file_size={leased.size})"
                )
            raw = leased.read_at(extent.offset, extent.length)
        if len(raw) != extent.length:
            raise DataCorruption("candidate extent is truncated or corrupt")
        values = np.frombuffer(
            bytearray(raw), dtype=extent.dtype, count=prod(extent.shape)
        ).reshape(extent.shape)
        already_verified = (
            verification is not None
            and page_version_id is not None
            and verification.is_verified(page_version_id, token)
        )
        if not already_verified:
            if content_checksum(values) != extent.checksum:
                raise DataCorruption("candidate extent is truncated or corrupt")
            if verification is not None and page_version_id is not None:
                verification.mark_verified(page_version_id, token)
        return values

    def create_disk_replica(self, page_version: PageVersion, data) -> Replica:
        if self._closed:
            raise RuntimeError("DiskStore is closed")
        array = np.asarray(data, dtype=np.dtype(page_version.dtype))
        if tuple(array.shape) != page_version.valid_region.shape:
            raise ValueError("disk payload shape does not match PageVersion valid region")
        array = np.ascontiguousarray(array)
        checksum = content_checksum(array)
        if page_version.content_checksum is not None and checksum != page_version.content_checksum:
            raise DataCorruption(
                f"payload checksum does not match PageVersion {page_version.page_version_id}"
            )

        # Keep the capacity check and file publication under the same lock.
        # A concurrent reservation must not slip in between them.
        with self._pack_lock:
            if self._tenant_limits is not None:
                raise ValueError("tenant backing requires attributed pack storage")
            self._check_payload_growth_locked(int(array.nbytes))
            final_path = self.pages_directory / self._filename(page_version.page_version_id)
            temporary_path = final_path.with_suffix(".tmp")
            replaced = False
            try:
                try:
                    array.tofile(temporary_path)
                    if self.durable:
                        self._fsync_path(temporary_path)
                    temporary_path.replace(final_path)
                    replaced = True
                    if self.durable:
                        self._fsync_path(final_path)
                        _fsync_directory(self.pages_directory)
                finally:
                    temporary_path.unlink(missing_ok=True)
            except BaseException:
                # A surviving temporary or unpublished final file is not
                # included in used_bytes. Do not admit further allocations.
                if replaced or temporary_path.exists() or (
                        final_path.exists()
                        and self._paths.get(page_version.page_version_id) != final_path):
                    self._capacity_uncertain = True
                raise

            replica = Replica(
                replica_id=f"disk-replica-{uuid4().hex}",
                page_version_id=page_version.page_version_id,
                tier="SSD",
                allocation_id=f"disk-allocation-{uuid4().hex}",
                byte_offset=0,
                byte_length=int(array.nbytes),
            )
            try:
                self.catalog.add(replica)
                self._paths[page_version.page_version_id] = final_path
            except BaseException:
                self._capacity_uncertain = True
                raise
            return replica

    def read_page(self, page_version: PageVersion, *, verification=None) -> np.ndarray:
        if self._closed:
            raise RuntimeError("DiskStore is closed")
        replica = self.catalog.find_valid_disk_replica(page_version.page_version_id)
        if replica is None:
            raise DataUnavailable(
                f"no valid backing replica for PageVersion {page_version.page_version_id}"
            )
        try:
            reader, extent = self._leased_extent(page_version.page_version_id)
        except FileNotFoundError as exc:
            raise DataUnavailable("page pack backing file is missing") from exc
        if extent is not None:
            with reader:
                token = reader.token
                try:
                    return self.read_extent(
                        extent,
                        verification=verification,
                        page_version_id=page_version.page_version_id,
                        token=token,
                    )
                except DataCorruption:
                    self.catalog.set_validity(replica.replica_id, "INVALID")
                    raise
        path = self._paths.get(page_version.page_version_id)
        if path is None or not path.is_file():
            raise DataUnavailable(
                f"backing file missing for PageVersion {page_version.page_version_id}"
            )

        dtype = np.dtype(page_version.dtype)
        expected_count = int(np.prod(page_version.valid_region.shape))
        values = np.fromfile(path, dtype=dtype)
        if values.size != expected_count:
            raise DataCorruption(
                f"backing file size mismatch for PageVersion {page_version.page_version_id}"
            )
        array = values.reshape(page_version.valid_region.shape)
        token = self._file_token(path)
        already_verified = (
            verification is not None
            and verification.is_verified(page_version.page_version_id, token)
        )
        if not already_verified:
            actual = content_checksum(array)
            if page_version.content_checksum is not None and actual != page_version.content_checksum:
                self.catalog.set_validity(replica.replica_id, "INVALID")
                raise DataCorruption(
                    f"checksum mismatch for backing PageVersion {page_version.page_version_id}"
                )
            if verification is not None:
                verification.mark_verified(page_version.page_version_id, token)
        return np.array(array, copy=True, order="C")

    def read_region_into(self, page_version, region, output, *, verified=None,
                         scratch_bytes=65536, verification=None, _retry=True):
        """Read a rectangular slice without allocating the entire backing Page."""
        region.validate_within(page_version.valid_region.shape)
        version_id = page_version.page_version_id
        replica = self.catalog.find_valid_disk_replica(version_id)
        if replica is None:
            raise DataUnavailable(f"no valid backing replica for {version_id}")
        extent = self._extents.get(version_id)
        path = extent.pack.path if extent is not None else self._paths.get(version_id)
        if path is None:
            raise DataUnavailable(f"no backing file for {version_id}")
        offset = replica.byte_offset
        token = self._file_token(path)
        dtype = np.dtype(page_version.dtype)
        page_shape = page_version.valid_region.shape
        if output.dtype != dtype or output.shape != region.shape:
            raise ValueError("output must match the region shape and Page dtype")
        read_started_ns = monotonic_ns()
        try:
            with path.open("rb") as stream:
                if verification is not None:
                    already_verified = verification.is_verified(version_id, token)
                else:
                    already_verified = verified is not None and version_id in verified
                if not already_verified:
                    stream.seek(offset)
                    digest = sha256()
                    remaining = replica.byte_length
                    while remaining:
                        chunk = stream.read(min(scratch_bytes, remaining))
                        if not chunk:
                            raise DataCorruption(f"truncated backing Page {version_id}")
                        digest.update(chunk)
                        remaining -= len(chunk)
                    if page_version.content_checksum is not None and digest.hexdigest() != page_version.content_checksum:
                        raise DataCorruption(f"checksum mismatch for backing Page {version_id}")
                    if verification is not None:
                        verification.mark_verified(version_id, token)
                    elif verified is not None:
                        verified[version_id] = None
                        if len(verified) > 16:
                            verified.popitem(last=False)
                elif verified is not None and version_id in verified:
                    verified.move_to_end(version_id)
                if region == Region.full(page_shape) and output.flags.c_contiguous:
                    stream.seek(offset)
                    if stream.readinto(memoryview(output).cast("B")) != output.nbytes:
                        raise DataCorruption(f"truncated backing Page {version_id}")
                    read_ended_ns = monotonic_ns()
                    checksum_bytes = 0 if already_verified else replica.byte_length
                    self._record_resource_event(
                        "ssd_read",
                        resource_id=replica.allocation_id,
                        page_id=version_id,
                        source_tier="ssd",
                        destination_tier="host",
                        bytes=checksum_bytes + int(output.nbytes),
                        start_ns=read_started_ns,
                        end_ns=read_ended_ns,
                        status="completed",
                        metadata={
                            "path": "read_region_into",
                            "logical_output_bytes": int(output.nbytes),
                            "checksum_read_bytes": int(checksum_bytes),
                            "byte_semantics": "estimated_file_bytes_read",
                            "timing_scope": "host_wall_storage_read_and_verify",
                        },
                    )
                    return
                strides = tuple(prod(page_shape[axis+1:]) for axis in range(len(page_shape)-1))
                for row in np.ndindex(region.shape[:-1]):
                    start = sum((index + origin) * stride
                                for index, origin, stride in zip(row, region.starts, strides))
                    stream.seek(offset + (start + region.starts[-1]) * dtype.itemsize)
                    target = output[row]
                    if stream.readinto(memoryview(target).cast("B")) != target.nbytes:
                        raise DataCorruption(f"truncated backing Page {version_id}")
            read_ended_ns = monotonic_ns()
            checksum_bytes = 0 if already_verified else replica.byte_length
            self._record_resource_event(
                "ssd_read",
                resource_id=replica.allocation_id,
                page_id=version_id,
                source_tier="ssd",
                destination_tier="host",
                bytes=checksum_bytes + int(output.nbytes),
                start_ns=read_started_ns,
                end_ns=read_ended_ns,
                status="completed",
                metadata={
                    "path": "read_region_into",
                    "logical_output_bytes": int(output.nbytes),
                    "checksum_read_bytes": int(checksum_bytes),
                    "byte_semantics": "estimated_file_bytes_read",
                    "timing_scope": "host_wall_storage_read_and_verify",
                },
            )
        except FileNotFoundError as exc:
            # Compaction may have replaced this pack between resolving the extent
            # and opening it. Retry once against the refreshed mapping instead of
            # reporting a reachable Page as unavailable.
            with self._pack_lock:
                moved = self._extents.get(version_id) is not extent
            if _retry and moved:
                return self.read_region_into(
                    page_version, region, output, verified=verified,
                    scratch_bytes=scratch_bytes, verification=verification,
                    _retry=False,
                )
            raise DataUnavailable(f"backing file missing for {version_id}") from exc
        except DataCorruption:
            self.catalog.set_validity(replica.replica_id, "INVALID")
            self._record_resource_event(
                "ssd_read",
                resource_id=replica.allocation_id,
                page_id=version_id,
                source_tier="ssd",
                destination_tier="host",
                bytes=max(1, int(output.nbytes)),
                start_ns=read_started_ns,
                end_ns=monotonic_ns(),
                status="failed",
                reason="DataCorruption",
                metadata={"path": "read_region_into", "byte_semantics": "failed_read_attempt"},
            )
            raise

    def discard_page_version(self, page_version_id: str) -> None:
        with self._pack_lock:
            path = self._paths.get(page_version_id)
            if path is not None:
                path.unlink(missing_ok=True)
                del self._paths[page_version_id]
            extent = self._extents.get(page_version_id)
            if extent is not None:
                pack = extent.pack
                pack.published_refs -= 1
                try:
                    self._reclaim_pack(pack)
                except OSError:
                    pack.published_refs += 1
                    raise
                del self._extents[page_version_id]
            for replica in self.catalog.for_page(page_version_id):
                self.catalog.remove(replica.replica_id)

    # -- durability ------------------------------------------------------- #

    @staticmethod
    def _fsync_path(path: Path) -> None:
        with open(path, "r+b") as stream:
            os.fsync(stream.fileno())

    def flush_durable(self) -> None:
        """Force every candidate pack to stable storage before journaling."""
        if not self.durable:
            return
        with self._pack_lock:
            flushed_pack = False
            for pack in self._packs.values():
                writer = pack.writer
                if writer is None or getattr(writer, "closed", True):
                    continue
                writer.flush()
                os.fsync(writer.fileno())
                flushed_pack = True
            if flushed_pack:
                _fsync_directory(self.packs_directory)

    @staticmethod
    def _extent_info(file_name: str, extent: "PackExtent") -> dict:
        return {
            "kind": "pack",
            "file": file_name,
            "offset": extent.offset,
            "length": extent.length,
            "shape": list(extent.shape),
            "dtype": extent.dtype,
            "checksum": extent.checksum,
        }

    def storage_info(self, page_version_id: str):
        extent = self._extents.get(page_version_id)
        if extent is not None:
            return self._extent_info(extent.pack.path.name, extent)
        path = self._paths.get(page_version_id)
        if path is None:
            return None
        return {"kind": "file", "file": path.name, "length": int(path.stat().st_size)}

    def _leased_extent(self, page_version_id: str):
        """Pin the current pack extent for one read.

        Compaction holds ``_pack_lock`` while it swaps the extent mapping and
        closes the source pack, so leasing under the same lock means a reader
        either sees the old extent while its file still exists, or the new one.
        """
        with self._pack_lock:
            extent = self._extents.get(page_version_id)
            if extent is None:
                return None, None
            had_reader = extent.pack.reader is not None
            reader = extent.pack.open_reader()
            if not had_reader:
                self.pack_reader_opens += 1
            # LRU bookkeeping must happen before the lease: evicting a reader
            # waits for its leases, and a lease holder never takes ``_pack_lock``.
            self._note_reader_use(extent.pack)
            reader.lease()
            return reader, extent

    def register_recovered_extent(self, page_version_id, storage) -> None:
        """Re-attach a published pack extent that recovery read from the journal."""
        path = self.packs_directory / storage["file"]
        pack = self._packs.get(path)
        if pack is None:
            pack = _PagePack(
                path,
                _ClosedWriter(),
                size=int(path.stat().st_size),
                published_refs=0,
                owned=False,
            )
            self._packs[path] = pack
            self._pack_bytes += pack.size
        extent = PackExtent(
            pack,
            int(storage["offset"]),
            int(storage["length"]),
            tuple(storage["shape"]),
            storage["dtype"],
            storage["checksum"],
        )
        pack.published_refs += 1
        self._extents[page_version_id] = extent
        self.catalog.add(
            Replica(
                f"disk-replica-{uuid4().hex}", page_version_id, "SSD",
                pack.path.stem, extent.offset, extent.length,
            )
        )

    def register_recovered_page_file(self, page_version_id, storage) -> None:
        path = self.pages_directory / storage["file"]
        self._paths[page_version_id] = path
        self.catalog.add(
            Replica(
                f"disk-replica-{uuid4().hex}", page_version_id, "SSD",
                path.stem, 0, int(path.stat().st_size),
            )
        )

    # -- compaction ------------------------------------------------------- #

    def compact(
        self, *, min_dead_ratio: float = 0.5, min_dead_bytes: int = 4 << 20
    ) -> tuple[int, int, int]:
        """Rewrite packs whose dead-byte ratio crossed the compaction threshold.

        Returns ``(packs_compacted, bytes_reclaimed, packs_skipped)``.
        """
        compacted = 0
        reclaimed = 0
        skipped = 0
        with self._pack_lock:
            if self._closed:
                return 0, 0, 0
            for pack in list(self._packs.values()):
                writer = pack.writer
                if writer is not None and not getattr(writer, "closed", True):
                    # Still open: candidate staging data, never compacted.
                    continue
                if self._tenant_limits is not None and pack.owned:
                    continue
                live = [
                    (page_version_id, extent)
                    for page_version_id, extent in self._extents.items()
                    if extent.pack is pack
                ]
                live_bytes = sum(extent.length for _, extent in live)
                dead = pack.size - live_bytes
                if dead <= 0 or dead < min_dead_bytes:
                    continue
                if pack.size == 0 or dead / pack.size <= min_dead_ratio:
                    continue
                if (
                    self._capacity_uncertain
                    or (self._capacity_bytes is not None
                        and self.used_bytes + self._reserved_payload_bytes + live_bytes > self._capacity_bytes)
                ):
                    self.compaction_skipped_count += 1
                    skipped += 1
                    continue
                try:
                    self._check_tenant_growth_locked(pack.tenant_id, live_bytes)
                except ResourceBudgetExceeded:
                    self.compaction_skipped_count += 1
                    skipped += 1
                    continue
                # U2 mode retains dead pack bytes until physical reclaim.
                # Compaction is disabled until relocation has its own receipts.
                if self._backing_authority is not None:
                    skipped += 1
                    self.compaction_skipped_count += 1
                    continue
                destination = self.packs_directory / f"{uuid4().hex}.pack"
                replacement = _PagePack(
                    destination, destination.open("x+b", buffering=0), tenant_id=pack.tenant_id
                )
                new_extents = {}
                journaled = False
                try:
                    offset = 0
                    with pack.path.open("rb") as source:
                        for page_version_id, extent in sorted(
                            live, key=lambda item: item[1].offset
                        ):
                            source.seek(extent.offset)
                            remaining = extent.length
                            while remaining:
                                chunk = source.read(min(1 << 20, remaining))
                                if not chunk:
                                    raise OSError(
                                        "page pack truncated during compaction"
                                    )
                                if replacement.writer.write(chunk) != len(chunk):
                                    raise OSError(
                                        "short write during pack compaction"
                                    )
                                remaining -= len(chunk)
                            new_extents[page_version_id] = PackExtent(
                                replacement, offset, extent.length,
                                extent.shape, extent.dtype, extent.checksum,
                            )
                            offset += extent.length
                    replacement.writer.flush()
                    if self.durable:
                        os.fsync(replacement.writer.fileno())
                    replacement.writer.close()
                    if self.durable:
                        # Recovery must be able to open the replacement name
                        # before the relocation record makes it authoritative.
                        _fsync_directory(self.packs_directory)
                    if self.extent_recorder is not None:
                        # From here on the journal may reference the replacement
                        # pack, so it must survive a failure in this block.
                        journaled = True
                        self.extent_recorder([
                            (page_version_id, self._extent_info(destination.name, extent))
                            for page_version_id, extent in new_extents.items()
                        ])
                except BaseException:
                    try:
                        replacement.writer.close()
                        if not journaled:
                            destination.unlink(missing_ok=True)
                        else:
                            self._capacity_uncertain = True
                    except BaseException:
                        self._capacity_uncertain = True
                        raise
                    raise

                replacement.size = offset
                replacement.owned = False
                replacement.published_refs = len(new_extents)
                self._packs[destination] = replacement
                self._pack_bytes += offset
                for page_version_id, extent in new_extents.items():
                    self._extents[page_version_id] = extent
                    for replica in tuple(self.catalog.for_page(page_version_id)):
                        if replica.tier != "SSD":
                            continue
                        self.catalog.remove(replica.replica_id)
                        self.catalog.add(
                            Replica(
                                replica.replica_id, page_version_id, "SSD",
                                destination.stem, extent.offset, extent.length,
                                replica.validity,
                            )
                        )
                pack.published_refs = 0
                try:
                    self._reclaim_pack(pack)
                except OSError:
                    pass
                reclaimed += dead
                compacted += 1
        self.packs_compacted += compacted
        self.compaction_bytes_reclaimed += reclaimed
        return compacted, reclaimed, skipped

    def payload_accounting(self):
        """Authoritative managed bytes, including unreclaimed pack fragments.

        A published extent shares its pack allocation: never count both as
        separate physical charges. Reservation measures only unwritten bytes.
        Owned packs remain candidate allocations until the transaction closes.
        """
        with self._pack_lock:
            owned = sum(p.size for p in self._packs.values() if p.owned)
            sealed = self._pack_bytes - owned
            published = sum(e.length for e in self._extents.values() if not e.pack.owned)
            standalone = sum(path.stat().st_size for path in self._paths.values() if path.exists())
            retained = sealed - published
            used = self._pack_bytes + standalone
            reserved = self._reserved_payload_bytes
            return dict(
                capacity_bytes=self._capacity_bytes, used_bytes=used,
                reserved_bytes=reserved, candidate_bytes=owned,
                published_pack_bytes=published, retained_pack_bytes=retained,
                standalone_bytes=standalone,
                capacity_known=not self._closed and not self._capacity_uncertain and retained >= 0,
            )

    @property
    def used_bytes(self) -> int:
        with self._pack_lock:
            return self._pack_bytes + sum(path.stat().st_size for path in self._paths.values() if path.exists())

    def close(self) -> None:
        with self._pack_lock:
            if self._closed:
                return
            self._closed = True
            for pack in self._packs.values():
                pack.readable = False
                pack.close_reader()
                pack.writer.close()
            self._reader_order.clear()
            if self._temporary_directory is not None:
                self._temporary_directory.cleanup()
            for pack in self._packs.values():
                self._return_pack_backing(pack)
            self._paths.clear()
            self._extents.clear()
            self._packs.clear()
            self._pack_bytes = 0
            self._payload_reservations.clear()
            self._reserved_payload_bytes = 0
