"""Adapt an existing grouped page backend to generic segment ownership."""

import torch

from memt_sglang.runtime.matrix.execution import MatrixRuntime, MatrixStep
from memt_sglang.runtime.matrix.pages import PageManager
from memt_sglang.runtime.matrix.plans import UpdatePlan


class MatrixPoolBridge:
    """Own logical pages while the supplied backend retains physical capacity."""


    def __init__(
        self, pool, contract, groups, *, ledger=None, scratch_bytes=0, tenancy=None
    ):
        self.contract = contract
        self.ledger = ledger
        self.groups = {group: tuple(ids) for group, ids in groups.items()}
        self.keys = {
            group: tuple(
                key
                for matrix_id in matrix_ids
                for key, _ in contract.descriptors[matrix_id].tiles()
            )
            for group, matrix_ids in self.groups.items()
        }
        self.pages = PageManager(
            {shape: backend.capacity for shape, backend in pool.page_pools.items()},
            # The managed byte budget covers resident pages plus the scratch
            # pool used by windowed (TILED) stage reads.
            max_bytes=pool.matrix_hbm_bytes if pool.host_backed else pool.nbytes + scratch_bytes,
            device=pool.device,
            pools=pool.page_pools,
            ledger=ledger,
            scratch_bytes=scratch_bytes,
            host_budget_bytes=pool.matrix_host_bytes if pool.host_backed else None,
            window_bytes=pool.matrix_window_bytes if pool.host_backed else 0,
            buffers=pool.matrix_buffers,
        )
        self.runtime = MatrixRuntime(self.pages, ledger=ledger, tenancy=tenancy)
        self.segments = self.runtime.segments
        self._bundles = {}
        self._transfer_uses = {}
        self._slot_pins = {}

    def create(self, object_id):
        self.segments.create(object_id, self.contract)

    def drop(self, object_id):
        self._bundles.pop(object_id, None)
        self.segments.drop(object_id)
        self.runtime.release_resident(object_id)

    def bundle(self, object_id):
        segment = self.segments.active[object_id]
        cached = self._bundles.get(object_id)
        if cached is not None and cached[0] is segment:
            return cached[1]
        bundle = {
            group: tuple(self.pages.leases([segment.table.get(key) for key in keys]))
            for group, keys in self.keys.items()
        }
        self._bundles[object_id] = (segment, bundle)
        return bundle

    def _refs_for(self, object_id):
        segment = self.segments.active[object_id]
        return tuple(ref for _, ref in segment.table.items())

    def validate_slot(self, object_id):
        for ref in self._refs_for(object_id):
            self.pages._record(ref)

    def validate_access(self, object_id, *, owner=None):
        for ref in self._refs_for(object_id):
            self.pages._view(ref, owner=owner)

    def validate_read(self, object_id):
        self.validate_access(object_id)

    def acquire_transfer(self, object_id, owner):
        key = (object_id, owner)
        if key in self._transfer_uses:
            raise RuntimeError("duplicate matrix transfer owner")
        use = self.pages.use(
            self._refs_for(object_id),
            attribution=(object_id, owner),
        )
        use.__enter__()
        self._transfer_uses[key] = use

    def release_transfer(self, object_id, owner):
        use = self._transfer_uses.pop((object_id, owner))
        use.__exit__(None, None, None)

    def pin_slot(self, object_id, owner):
        key = (object_id, owner)
        if key in self._slot_pins:
            raise RuntimeError("duplicate matrix slot pin owner")
        use = self.pages.use(
            self._refs_for(object_id),
            attribution=(object_id, owner),
        )
        use.__enter__()
        self._slot_pins[key] = use

    def unpin_slot(self, object_id, owner):
        use = self._slot_pins.pop((object_id, owner))
        use.__exit__(None, None, None)

    def page_views(self, layer, object_id):
        segment = self.segments.active[object_id]
        return tuple(
            self.pages._view(segment.table.get(key))
            for key in self.keys[layer]
        )

    def page_table(self, layer, object_ids):
        keys = self.keys[layer]
        addresses = []
        for object_id in object_ids:
            if object_id < 0:
                addresses.extend([0] * len(keys))
                continue
            segment = self.segments.active[object_id]
            for key in keys:
                ref = segment.table.get(key)
                self.pages._view(ref)
                lease = self.pages.lease(ref)
                pool = self.pages.pools[lease.geometry]
                addresses.append(pool.views[lease.physical.slot_id].data_ptr())
        return torch.tensor(
            addresses, dtype=torch.int64, device=self.pages.device
        ).view(len(object_ids), len(keys))

    def validate_version(self, object_id, version):
        from memt_sglang.protocol import SessionError

        for ref in self._refs_for(object_id):
            lease = self.pages.lease(ref)
            pool = self.pages.pools[lease.geometry]
            if pool.versions[lease.physical.slot_id] != version:
                raise SessionError("Page version does not match the matrix replica")

    @property
    def object_ids(self):
        return self.segments.active.keys()

    def step(self, access, *, request_id=None):
        return MatrixStep(self.runtime, access, request_id=request_id)

    def _update(self, matrix_ids):
        return UpdatePlan(
            tuple(
                self.contract.descriptors[matrix_id].region for matrix_id in matrix_ids
            )
        )

    def _capture_versions(self, object_id):
        return {
            group: tuple(
                self.pages.pools[page.geometry].versions[page.physical.slot_id]
                for page in pages
            )
            for group, pages in self.bundle(object_id).items()
        }

    def _restore_versions(self, object_id, versions):
        for group, pages in self.bundle(object_id).items():
            for page, version in zip(pages, versions[group], strict=True):
                self.pages.pools[page.geometry].versions[page.physical.slot_id] = version

    def write(self, object_id, group, value, *, owner=None):
        versions = self._capture_versions(object_id)
        matrix_ids = self.groups[group]
        plan = self._update(matrix_ids)
        with self.runtime.transactions.begin(
            object_id,
            plan,
            consumer=self.contract.compatibility,
            owner=owner,
        ) as transaction:
            for index, matrix_id in enumerate(matrix_ids):
                descriptor = self.contract.descriptors[matrix_id]
                data = value[0, index] if value is not None else None
                if data is None:
                    data = torch.zeros(
                        descriptor.shape, dtype=torch.float32, device=self.pages.device
                    )
                transaction.write(descriptor.region, data)
            transaction.commit()
        self._bundles.pop(object_id, None)
        self._restore_versions(object_id, versions)

    def copy(self, source, destination, *, owner=None):
        versions = self._capture_versions(destination)
        matrix_ids = tuple(self.contract.descriptors)
        plan = self._update(matrix_ids)
        with self.segments.snapshot(
            source, consumer=self.contract.compatibility
        ) as base:
            with self.runtime.transactions.begin(
                destination,
                plan,
                consumer=self.contract.compatibility,
                owner=owner,
            ) as transaction:
                for descriptor in self.contract.matrices:
                    for key, tile in descriptor.tiles():
                        self.pages.copy(
                            base.table.get(key),
                            transaction.owned[key],
                            *tile.shape,
                            owner=owner,
                            attribution=(destination, None),
                        )
                    transaction.mark_written(descriptor.region)
                transaction.commit()
        self._bundles.pop(destination, None)
        self._restore_versions(destination, versions)

    def set_version(self, object_id, version):
        segment = self.segments.active[object_id]
        shared = set()
        if version is None:
            for other_id, other in self.segments.active.items():
                if other_id != object_id:
                    shared.update(ref for _, ref in other.table.items())
        for _, ref in segment.table.items():
            if ref in shared:
                continue
            lease = self.pages.lease(ref)
            self.pages.pools[lease.geometry].versions[lease.physical.slot_id] = version

    def collect(self):
        if self.pages.replicas is not None:
            self.pages.replicas.drain()
        self.pages.poll()
        if (
            self.pages.cleanup_errors
            or self.segments.quarantined_snapshots
            or any(record.references == 0 for record in self.pages.records.values())
        ):
            self.segments.collect()
        self.runtime.sync_quarantine()
        for object_id in tuple(self.runtime._resident_tickets):
            if object_id not in self.segments.active:
                self.runtime.release_resident(object_id)
