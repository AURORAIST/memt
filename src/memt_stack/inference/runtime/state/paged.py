"""Segment leases backed by independently allocated full-head GPU pages."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from memt_stack.inference.runtime.matrix.page_table import metadata_budget_bytes
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.page_pool import PagePool


class _PageBundles(Mapping):
    def __init__(self, pool):
        self.pool = pool
        self.native = {}

    def __getitem__(self, slot):
        delegate = self.pool.matrix_delegate
        return delegate.bundle(slot) if delegate is not None else self.native[slot]

    def __iter__(self):
        if self.pool.external_storage:
            return iter(self.pool._slots._allocated)
        delegate = self.pool.matrix_delegate
        return iter(delegate.object_ids if delegate is not None else self.native)

    def __len__(self):
        if self.pool.external_storage:
            return len(self.pool._slots._allocated)
        delegate = self.pool.matrix_delegate
        return len(delegate.object_ids if delegate is not None else self.native)


@dataclass(frozen=True)
class PageLayer:
    shape: tuple
    device: torch.device
    dtype: torch.dtype = torch.float32


class PagedStatePool(StatePool):
    state_layout = "paged"

    def __init__(
        self,
        *args,
        page_slab_bytes=2 << 20,
        backend_layout="paged",
        matrix_hbm_bytes=0,
        matrix_host_bytes=0,
        matrix_window_bytes=0,
        matrix_buffers=1,
        external_storage=False,
        **kwargs,
    ):
        if backend_layout not in ("paged", "contiguous"):
            raise ValueError("Unknown physical page backend layout")
        if type(external_storage) is not bool:
            raise TypeError("external_storage must be a boolean")
        if external_storage and any(
            (matrix_hbm_bytes, matrix_host_bytes, matrix_window_bytes)
        ):
            raise ValueError(
                "External storage cannot be combined with MemT HBM/Host page budgets"
            )
        self.external_storage = external_storage
        self.backend_layout = backend_layout
        self.matrix_hbm_bytes = matrix_hbm_bytes
        self.matrix_host_bytes = matrix_host_bytes
        self.matrix_window_bytes = matrix_window_bytes
        self.matrix_buffers = matrix_buffers
        self.host_backed = matrix_hbm_bytes > 0
        if self.host_backed and (matrix_host_bytes <= 0 or matrix_window_bytes <= 0):
            raise ValueError("Bounded HBM requires explicit Host and window budgets")
        if (
            self.host_backed
            and matrix_hbm_bytes < (matrix_buffers + 8) * matrix_window_bytes
        ):
            raise ValueError(
                "HBM budget must cover physical windows and declared execution scratch"
            )
        self.page_slab_bytes = page_slab_bytes
        self.page_pools = {}
        self.matrix_delegate = None
        self.bundles = _PageBundles(self)
        self._transfer_pages = {}
        self._pinned_pages = {}
        self._external_versions = {}
        if type(page_slab_bytes) is not int or page_slab_bytes < 1:
            raise ValueError("Page slab bytes must be a positive integer")
        super().__init__(*args, **kwargs)

    def _allocate_storage(self):
        counts = {}
        tensors = {}
        page_device = "cpu" if self.host_backed else self.device
        if self.external_storage:
            for shape in self.geometry.layer_shapes.values():
                if len(shape) != 4 or shape[0] != 1:
                    raise ValueError("Paged state expects local layer shape [1,H,K,V]")
            return {
                layer: PageLayer((self.capacity, *shape), self.device)
                for layer, shape in self.geometry.layer_shapes.items()
            }
        if self.host_backed:
            required = 2 * self.matrix_buffers * self.matrix_window_bytes
            count = sum(
                (self.capacity + self.max_commits) * shape[1]
                for shape in self.geometry.layer_shapes.values()
            )
            required += metadata_budget_bytes(count)
            for shape in self.geometry.layer_shapes.values():
                payload = shape[-1] * shape[-2] * 4
                stride = (
                    ((payload + 255) // 256) * 256
                    if self.backend_layout == "paged"
                    else payload
                )
                required += (self.capacity + self.max_commits) * shape[1] * (stride + 8)
            if required > self.matrix_host_bytes:
                raise MemoryError(
                    "Pageable pages, metadata and pinned staging exceed Host budget"
                )
        for shape in self.geometry.layer_shapes.values():
            if len(shape) != 4 or shape[0] != 1:
                raise ValueError("Paged state expects local layer shape [1,H,K,V]")
            key = tuple(shape[-2:])
            # Dense COW commits need a new candidate while the prior candidate
            # is still the readable source. Reserve physical pages separately
            # from logical state slots, including fully occupied session pools.
            count = (self.capacity + self.max_commits) * shape[1]
            counts[key] = counts.get(key, 0) + count
            if self.backend_layout == "contiguous":
                tensors.setdefault(key, []).append(
                    torch.zeros(
                        (self.capacity + self.max_commits, *shape),
                        device=page_device,
                        dtype=torch.float32,
                    )
                )
        self.page_pools = {
            key: PagePool(
                key,
                count,
                page_device,
                slab_bytes=self.page_slab_bytes,
                tensors=tensors.get(key),
            )
            for key, count in counts.items()
        }
        return {
            layer: PageLayer((self.capacity, *shape), self.device)
            for layer, shape in self.geometry.layer_shapes.items()
        }

    @property
    def nbytes(self):
        if self.external_storage:
            return 0
        if self.host_backed:
            return self.matrix_buffers * self.matrix_window_bytes
        return sum(pool.nbytes for pool in self.page_pools.values())

    @property
    def host_nbytes(self):
        if self.external_storage:
            return 0
        return (
            sum(pool.nbytes for pool in self.page_pools.values())
            if self.host_backed
            else 0
        )

    def install_matrix_delegate(self, delegate):
        if self.external_storage:
            raise RuntimeError(
                "Use install_external_backend() for externally owned state storage"
            )
        if self._slots._allocated or (
            self.matrix_delegate is not None and self.matrix_delegate.pages.records
        ):
            raise RuntimeError("Matrix delegation must precede state allocation")
        self.matrix_delegate = delegate

    def install_external_backend(self, backend):
        """Install the authoritative state backend before allocating any slots.

        Unlike MatrixPoolBridge, an external backend owns payload allocation and
        versions; this pool retains only logical slot leases and access guards.
        """
        if not self.external_storage:
            raise RuntimeError("external_storage=True is required")
        if self._slots._allocated or self.matrix_delegate is not None:
            raise RuntimeError("External backend installation must precede state allocation")
        required = (
            "create",
            "drop",
            "collect",
            "set_version",
            "write",
            "copy",
            "bundle",
            "step",
        )
        missing_methods = [
            name
            for name in required
            if not callable(getattr(backend, name, None))
        ]
        missing_attributes = [
            name for name in ("pages", "contract") if not hasattr(backend, name)
        ]
        if missing_methods or missing_attributes:
            missing = (*missing_methods, *missing_attributes)
            raise TypeError(
                "External backend does not satisfy MemoryStatePool; missing: "
                + ", ".join(missing)
            )
        self.matrix_delegate = backend

    def take_slot(self, *, tenant_id=None):
        if tenant_id is not None and not self.external_storage:
            raise ValueError("Tenant backing slot requires external storage")
        bundle = self._slots.take_slot()
        if self.external_storage and self.matrix_delegate is None:
            self._slots.return_slot(bundle)
            raise RuntimeError("Install an external backend before allocating state slots")
        if self.matrix_delegate is not None:
            try:
                if tenant_id is None:
                    self.matrix_delegate.create(bundle.slot_id)
                else:
                    self.matrix_delegate.create(bundle.slot_id, tenant_id=tenant_id)
                if self.external_storage:
                    self._external_versions[(bundle.slot_id, bundle.generation)] = None
            except BaseException:
                self._slots.return_slot(bundle)
                raise
            return bundle
        pages = {}
        acquired = []
        try:
            for layer, shape in self.geometry.layer_shapes.items():
                pool = self.page_pools[tuple(shape[-2:])]
                leases = []
                for _ in range(shape[1]):
                    page = pool.take()
                    acquired.append(page)
                    leases.append(page)
                pages[layer] = tuple(leases)
            self.bundles.native[bundle.slot_id] = pages
        except BaseException:
            for page in reversed(acquired):
                self.page_pools[page.geometry].release(page)
            self._slots.return_slot(bundle)
            raise
        return bundle

    def validate_slot(self, lease):
        super().validate_slot(lease)
        if self.external_storage:
            if (lease.slot_id, lease.generation) not in self._external_versions:
                from memt_stack.inference.protocol import SessionError

                raise SessionError("External state slot has no owned backend object")
            return
        for pages in self.bundles[lease.slot_id].values():
            for page in pages:
                self.page_pools[page.geometry].validate(page)

    def _pages(self, lease):
        self.validate_slot(lease)
        if self.external_storage:
            raise RuntimeError("External state storage has no MemT PagePool pages")
        return tuple(
            page for pages in self.bundles[lease.slot_id].values() for page in pages
        )

    def validate_access(self, lease, *, owner=None):
        self.validate_slot(lease)
        super().validate_access(lease, owner=owner)
        if self.external_storage:
            return
        for page in self._pages(lease):
            self.page_pools[page.geometry].slots.validate_access(
                page.physical, owner=owner
            )

    def validate_read(self, lease):
        self.validate_slot(lease)
        super().validate_read(lease)
        if self.external_storage:
            return
        for page in self._pages(lease):
            self.page_pools[page.geometry].slots.validate_read(page.physical)

    def acquire_transfer(self, lease, owner):
        self.validate_access(lease)
        if self.external_storage:
            super().acquire_transfer(lease, owner)
            self._transfer_pages[lease, owner] = ()
            return
        pages = self._pages(lease)
        super().acquire_transfer(lease, owner)
        acquired = []
        try:
            for page in pages:
                self.page_pools[page.geometry].slots.acquire_transfer(
                    page.physical, owner
                )
                acquired.append(page)
        except BaseException:
            for page in reversed(acquired):
                self.page_pools[page.geometry].slots.release_transfer(
                    page.physical, owner
                )
            super().release_transfer(lease, owner)
            raise
        self._transfer_pages[lease, owner] = pages

    def release_transfer(self, lease, owner):
        pages = self._transfer_pages[lease, owner]
        for page in pages:
            self.page_pools[page.geometry].slots.release_transfer(page.physical, owner)
        super().release_transfer(lease, owner)
        del self._transfer_pages[lease, owner]
        if self.matrix_delegate is not None and not self.external_storage:
            self.matrix_delegate.collect()

    def pin_slot(self, lease, owner):
        super().pin_slot(lease, owner)
        if self.external_storage:
            self._pinned_pages[lease, owner] = ()
            return
        pages = self._pages(lease)
        acquired = []
        try:
            for page in pages:
                self.page_pools[page.geometry].slots.pin_slot(page.physical, owner)
                acquired.append(page)
        except BaseException:
            for page in reversed(acquired):
                self.page_pools[page.geometry].slots.unpin_slot(page.physical, owner)
            super().unpin_slot(lease, owner)
            raise
        self._pinned_pages[lease, owner] = pages

    def unpin_slot(self, lease, owner):
        pages = self._pinned_pages[lease, owner]
        for page in pages:
            self.page_pools[page.geometry].slots.unpin_slot(page.physical, owner)
        super().unpin_slot(lease, owner)
        del self._pinned_pages[lease, owner]
        if self.matrix_delegate is not None and not self.external_storage:
            self.matrix_delegate.collect()

    def set_content_version(self, lease, version):
        if self.external_storage:
            self.validate_slot(lease)
            self.matrix_delegate.set_version(lease.slot_id, version)
            self._external_versions[(lease.slot_id, lease.generation)] = version
            return
        if self.matrix_delegate is not None:
            self.validate_slot(lease)
            self.matrix_delegate.set_version(lease.slot_id, version)
            return
        for page in self._pages(lease):
            self.page_pools[page.geometry].versions[page.physical.slot_id] = version

    def validate_content_version(self, lease, version):
        from memt_stack.inference.protocol import SessionError

        if self.external_storage:
            self.validate_slot(lease)
            if self._external_versions[(lease.slot_id, lease.generation)] != version:
                raise SessionError("External state version does not match the logical state")
            validator = getattr(self.matrix_delegate, "validate_version", None)
            if validator is not None:
                validator(lease.slot_id, version)
            return
        for page in self._pages(lease):
            if (
                self.page_pools[page.geometry].versions[page.physical.slot_id]
                != version
            ):
                raise SessionError(
                    "Page version does not match the segment GPU replica"
                )

    def page_views(self, layer, slot):
        if self.external_storage:
            raise RuntimeError("External state storage does not expose native page views")
        lease = self._lease(slot)
        self.validate_slot(lease)
        return tuple(
            self.page_pools[p.geometry].view(p) for p in self.bundles[slot][layer]
        )

    def _lease(self, slot):
        from memt_stack.inference.runtime.state.types import PhysicalSlotLease

        return PhysicalSlotLease(slot, self._slots._allocated.get(slot, -1))

    def read_layer(self, slot, layer):
        if self.external_storage:
            raise RuntimeError(
                "External state reads must use the active MemoryStep bindings"
            )
        return torch.stack(self.page_views(layer, slot)).unsqueeze(0)

    def _versions(self, lease):
        return {
            layer: tuple(
                self.page_pools[page.geometry].versions[page.physical.slot_id]
                for page in pages
            )
            for layer, pages in self.bundles[lease.slot_id].items()
        }

    def _restore_versions(self, lease, versions):
        for layer, pages in self.bundles[lease.slot_id].items():
            for page, version in zip(pages, versions[layer], strict=True):
                self.page_pools[page.geometry].versions[page.physical.slot_id] = version

    def write_layer(self, slot, layer, value, *, owner=None):
        if self.external_storage:
            lease = self._lease(slot)
            self.validate_access(lease, owner=owner)
            self.matrix_delegate.write(lease.slot_id, layer, value, owner=owner)
            return
        if self.matrix_delegate is not None:
            lease = self._lease(slot)
            self.validate_slot(lease)
            versions = self._versions(lease)
            self.matrix_delegate.write(lease.slot_id, layer, value, owner=owner)
            self._restore_versions(lease, versions)
            return
        for head, page in enumerate(self.page_views(layer, slot)):
            if value is None:
                page.zero_()
            else:
                page.copy_(value[0, head])

    def page_table(self, layer, slots):
        if self.external_storage:
            raise RuntimeError("External state storage does not expose native page tables")
        shape = self.geometry.layer_shapes[layer]
        pool = self.page_pools[tuple(shape[-2:])]
        ids = []
        valid = []
        for slot in slots:
            if slot < 0:
                ids.extend([0] * shape[1])
                valid.extend([False] * shape[1])
                continue
            self.validate_slot(self._lease(slot))
            ids.extend(page.physical.slot_id for page in self.bundles[slot][layer])
            valid.extend([True] * shape[1])
        indices = torch.tensor(ids, dtype=torch.int64, device=self.device)
        mask = torch.tensor(valid, dtype=torch.bool, device=self.device)
        return torch.where(mask, pool.addresses.index_select(0, indices), 0).view(
            len(slots), shape[1]
        )

    def zero_slot(self, lease):
        self.validate_access(lease)
        owner = object()
        self.acquire_transfer(lease, owner)
        try:
            zero = getattr(self.matrix_delegate, "zero", None)
            if self.external_storage and callable(zero):
                zero(lease.slot_id, owner=owner)
            else:
                for layer in self.storage:
                    self.write_layer(lease.slot_id, layer, None, owner=owner)
        finally:
            if self.external_storage:
                self.release_transfer(lease, owner)
            else:
                self._complete_mutation((lease,), owner)

    def copy_slot(self, source, destination):
        self.validate_access(source)
        self.validate_access(destination)
        owner = object()
        self.acquire_transfer(source, owner)
        try:
            self.acquire_transfer(destination, owner)
        except BaseException:
            self.release_transfer(source, owner)
            raise
        try:
            if self.external_storage:
                self.matrix_delegate.copy(
                    source.slot_id, destination.slot_id, owner=owner
                )
            elif self.matrix_delegate is not None:
                versions = self._versions(destination)
                self.matrix_delegate.copy(
                    source.slot_id, destination.slot_id, owner=owner
                )
                self._restore_versions(destination, versions)
            else:
                for layer in self.storage:
                    for read, write in zip(
                        self.page_views(layer, source.slot_id),
                        self.page_views(layer, destination.slot_id),
                        strict=True,
                    ):
                        write.copy_(read)
        finally:
            if self.external_storage:
                self.release_transfer(destination, owner)
                self.release_transfer(source, owner)
            else:
                self._complete_mutation((source, destination), owner)

    def return_slot(self, lease):
        if self.external_storage:
            self.validate_access(lease)
            self.matrix_delegate.drop(lease.slot_id)
            self._external_versions.pop((lease.slot_id, lease.generation), None)
        elif self.matrix_delegate is not None:
            self.validate_access(lease)
            self.matrix_delegate.drop(lease.slot_id)
        else:
            self.zero_slot(lease)
            for pages in self.bundles[lease.slot_id].values():
                for page in pages:
                    self.page_pools[page.geometry].release(page)
            del self.bundles.native[lease.slot_id]
        self._slots.return_slot(lease)
