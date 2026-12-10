# 适配器绑定：把 region 读写与页表地址解析包装到快照/事务上。

"""Matrix adapter bindings over snapshots and transactions."""

from contextlib import ExitStack

import torch

from memt_stack.inference.runtime.matrix.coverage import covers
from memt_stack.inference.runtime.matrix.resolution import resolve_refs


class MatrixBindings:
    def __init__(
        self,
        segments,
        snapshot,
        access,
        transaction=None,
        *,
        completion=None,
        object_id=None,
        request_id=None,
    ):
        self.segments, self.snapshot = segments, snapshot
        self.access, self.transaction = access, transaction
        self.completion = completion
        self._attribution = (object_id, request_id)
        self._stack = ExitStack()
        self._allocated = 0

    def read(self, region):
        if not covers(self.access.reads, region):
            raise ValueError("Adapter read exceeds its declared set")
        count = region.shape[0] * region.shape[1] * 4
        if self._allocated + count > self.access.scratch_bytes:
            raise MemoryError("Adapter exceeded its declared scratch requirement")
        output = self._stack.enter_context(
            self.segments.pages.scratch(region.shape, attribution=self._attribution)
        )
        self._allocated += count
        self.segments.read_into(
            self.snapshot, region, output, attribution=self._attribution
        )
        return output

    def write(self, region, value):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write(region, value)

    def write_sparse(self, matrix_id, coordinates, values):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write_sparse(matrix_id, coordinates, values)

    def read_page_table(self, keys, device):
        return self._address_tensor(keys, device, write=False)

    def write_page_table(self, keys, device):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        return self._address_tensor(keys, device, write=True)

    def _address_tensor(self, keys, device, *, write, out=None):
        pages = self.segments.pages
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and device == pages.device:
            table = self.transaction.owned if write else self.snapshot.table
            refs = self._resolve_refs(table, keys)
            # Retain current refs, not cached logical IDs, through completion.
            self._stack.enter_context(
                pages.pinned_addresses(
                    refs, completion=self.completion, attribution=self._attribution
                )
            )
            return pages.address_tensor(refs, out=out)
        result = torch.tensor(
            self._addresses(keys, write=write), dtype=torch.int64, device=device
        )
        return result if out is None else out.copy_(result)

    def _addresses(self, keys, *, write):
        table = self.transaction.owned if write else self.snapshot.table
        refs = self._resolve_refs(table, keys)
        return self._stack.enter_context(
            self.segments.pages.pinned_addresses(
                refs, completion=self.completion, attribution=self._attribution
            )
        )

    def _resolve_refs(self, table, keys):
        cache = getattr(self.segments, "page_resolutions", None)
        return resolve_refs(table, keys) if cache is None else cache.resolve(table, keys)

    def close(self):
        self._stack.close()


class MatrixBatchBindings:
    """Combine independent object bindings into one padded execution batch."""

    def __init__(self, readers, writers=None):
        self.readers, self.writers = tuple(readers), writers

    def read_page_table(self, keys, device):
        return self._page_table(self.readers, keys, device, write=False)

    def write_page_table(self, keys, device):
        if self.writers is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        return self._page_table(self.writers, keys, device, write=True)

    def _page_table(self, bindings, keys, device, *, write):
        if torch.device(device).type == "cuda":
            if len(bindings) == 1 and bindings[0] is not None:
                return (
                    bindings[0]
                    ._address_tensor(keys, device, write=write)
                    .view(1, len(keys))
                )
            # One output allocation, as in the old upload path. Padding writes
            # zeroes on device; non-padding rows copy the pool's metadata there.
            result = torch.empty(
                (len(bindings), len(keys)), dtype=torch.int64, device=device
            )
            for index, binding in enumerate(bindings):
                if binding is None:
                    result[index].zero_()
                else:
                    binding._address_tensor(
                        keys, device, write=write, out=result[index]
                    )
            return result
        addresses = []
        for binding in bindings:
            if binding is None:
                addresses.extend([0] * len(keys))
            else:
                addresses.extend(binding._addresses(keys, write=write))
        return torch.tensor(addresses, dtype=torch.int64, device=device).view(
            len(bindings), len(keys)
        )

    def mark_written(self, keys):
        if self.writers is None:
            raise RuntimeError("Read-only execution cannot mark writes")
        for binding in dict.fromkeys(x for x in self.writers if x is not None):
            transaction = binding.transaction
            transaction.mark_written_many(
                transaction.descriptors[key.matrix_id].region for key in keys
            )
