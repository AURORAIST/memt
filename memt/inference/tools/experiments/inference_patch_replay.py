"""Replay patch boundaries through the inference SegmentManager invalidation path.

This is a CPU correctness adapter, not a GPU performance benchmark. It keeps a
real inference matrix root, drops it through InvalidationCoordinator, rebuilds
from the replay's authoritative NumPy state, and verifies exact readback.
"""

from __future__ import annotations

import numpy as np
import torch

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime
from memt_stack.inference.runtime.matrix.invalidation import InvalidationCoordinator
from memt_stack.inference.runtime.matrix.ledger import Ledger
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import UpdatePlan


class InferencePatchReplay:
    """Own one inference-layer matrix root for a workload replay."""

    def __init__(self, initial_state: np.ndarray, *, page_side: int, max_pages: int, resource_ledger):
        if initial_state.dtype != np.float32 or initial_state.ndim != 2:
            raise ValueError("Inference patch replay requires a 2D FP32 matrix")
        if page_side < 1 or max_pages < 1:
            raise ValueError("page_side and max_pages must be positive")
        self.page_side = page_side
        self.resource_ledger = resource_ledger
        self.current_state = initial_state.copy()
        self.audit_ledger = Ledger()
        # PagePool rounds every physical page allocation to 256 bytes and adds
        # a small slot header. Two matrix capacities cover one active root or
        # one prepared rebuild root without relying on allocator overcommit.
        page_bytes = ((page_side * page_side * 4 + 255) // 256) * 256 + 8
        pool_capacity = 2 * max_pages
        pages = PageManager(
            {(page_side, page_side): pool_capacity},
            max_bytes=pool_capacity * page_bytes,
            ledger=self.audit_ledger,
        )
        self.runtime = MatrixRuntime(pages, ledger=self.audit_ledger)
        self.segments = self.runtime.segments
        self.object_id = "u53-inference-patch-replay"
        self.coordinator = InvalidationCoordinator(
            self.segments,
            ledger=self.audit_ledger,
            resource_ledger=resource_ledger,
        )
        initial_contract = self._contract(initial_state.shape)
        self.segments.create(
            self.object_id,
            initial_contract,
            {"matrix": torch.from_numpy(self.current_state.copy())},
        )
        self.coordinator.register(
            self.object_id,
            rebuild_source=lambda contract: {
                "matrix": torch.from_numpy(self.current_state.copy())
            },
        )
        self.invalidation_count = 0
        self.operation_count = 0
        self.rebuild_count = 0
        self.generations = [self.segments.active[self.object_id].generation]

    def _contract(self, shape):
        return MemoryContract(
            (MatrixDescriptor("matrix", tuple(shape), (self.page_side, self.page_side)),),
            CompatibilityDescriptor(
                "dynamic-matrix",
                "dense-fp32-v1",
                "region-assignment-v1",
                (("algorithm", "coordinate-writes-v1"),),
            ),
        )


    def _read_current(self):
        root = self.segments.active[self.object_id]
        descriptor = root.descriptors["matrix"]
        output = torch.empty(
            descriptor.shape, dtype=torch.float32, device=self.segments.pages.device
        )
        if descriptor.region is not None:
            self.segments.read_into(root, descriptor.region, output)
        return output.cpu().numpy()

    def verify_current(self, expected: np.ndarray):
        if not np.array_equal(self._read_current(), expected):
            raise AssertionError("Inference replay diverged before patch invalidation")

    def apply_event(self, event: dict, *, page_side: int):
        """Execute one non-patch workload operation through inference COW transactions."""
        op = event["op"]
        descriptor = self.segments.active[self.object_id].descriptors["matrix"]
        state = self.current_state
        seed = int(event.get("payload_seed", event["seq"]))

        if op == "append":
            count = int(event["count"])
            rng_values = [
                np.random.default_rng(seed + index)
                .standard_normal((page_side, page_side))
                .astype(np.float32)
                for index in range(count)
            ]
            addition = np.vstack(rng_values)
            new_descriptor = descriptor.resized(
                (descriptor.shape[0] + addition.shape[0], descriptor.shape[1])
            )
            region = Region(
                "matrix", descriptor.shape[0], new_descriptor.shape[0],
                0, new_descriptor.shape[1],
            )
            with self.runtime.transactions.begin(
                self.object_id, UpdatePlan((region,), (new_descriptor,))
            ) as transaction:
                transaction.write(region, torch.from_numpy(addition.copy()))
                transaction.commit()
            self.current_state = np.concatenate((state, addition), axis=0)

        elif op == "resize":
            target_pages = int(event["count"])
            new_shape = (target_pages * page_side, page_side)
            resized = np.zeros(new_shape, dtype=np.float32)
            rows = min(state.shape[0], new_shape[0])
            resized[:rows] = state[:rows]
            new_descriptor = descriptor.resized(new_shape)
            region = new_descriptor.region
            writes = () if region is None else (region,)
            with self.runtime.transactions.begin(
                self.object_id, UpdatePlan(writes, (new_descriptor,))
            ) as transaction:
                if region is not None:
                    transaction.write(region, torch.from_numpy(resized.copy()))
                transaction.commit()
            self.current_state = resized

        elif op == "write_sparse":
            page = int(event["page"])
            column = seed % page_side
            row = page * page_side + ((seed // page_side) % page_side)
            value = np.float32((seed % 997) / 997.0)
            region = Region("matrix", row, row + 1, column, column + 1)
            with self.runtime.transactions.begin(
                self.object_id, UpdatePlan((region,))
            ) as transaction:
                transaction.write_sparse(
                    "matrix",
                    torch.tensor([[row, column]], dtype=torch.int64),
                    torch.tensor([value], dtype=torch.float32),
                )
                transaction.commit()
            self.current_state = state.copy()
            self.current_state[row, column] = value

        elif op == "write_page":
            page = int(event["page"])
            row_data = (
                np.random.default_rng(seed)
                .standard_normal((page_side, page_side))
                .astype(np.float32)
            )
            region = Region(
                "matrix", page * page_side, (page + 1) * page_side, 0, page_side
            )
            with self.runtime.transactions.begin(
                self.object_id, UpdatePlan((region,))
            ) as transaction:
                transaction.write(region, torch.from_numpy(row_data.copy()))
                transaction.commit()
            self.current_state = state.copy()
            self.current_state[region.row_start:region.row_stop, :] = row_data

        elif op == "write_all":
            replacement = np.vstack(
                [
                    np.random.default_rng(seed + index)
                    .standard_normal((page_side, page_side))
                    .astype(np.float32)
                    for index in range(state.shape[0] // page_side)
                ]
            )
            region = descriptor.region
            with self.runtime.transactions.begin(
                self.object_id, UpdatePlan((region,))
            ) as transaction:
                transaction.write(region, torch.from_numpy(replacement.copy()))
                transaction.commit()
            self.current_state = replacement

        elif op == "read":
            page = int(event["page"])
            region = Region(
                "matrix", page * page_side, (page + 1) * page_side, 0, page_side
            )
            root = self.segments.active[self.object_id]
            output = torch.empty(
                region.shape, dtype=torch.float32, device=self.segments.pages.device
            )
            self.segments.read_into(root, region, output)
            wanted = self.current_state[
                region.row_start:region.row_stop, :
            ]
            if not np.array_equal(output.cpu().numpy(), wanted):
                raise AssertionError(
                    f"Inference replay read mismatch at seq={event['seq']}"
                )
            self.operation_count += 1
            return True

        else:
            raise ValueError(f"Unsupported inference replay operation {op!r}")

        self.operation_count += 1
        return False

    def invalidate(self, state: np.ndarray, *, patch_id: str, model_version: str):
        self.verify_current(state)
        self._set_state(state)
        result = self.coordinator.invalidate(
            self.object_id,
            "local",
            "workload_patch_boundary",
            require_rebuild=True,
            patch_id=patch_id,
            model_version=model_version,
        )
        if result.object_ids != (self.object_id,):
            raise AssertionError("Inference invalidation did not target the replay root")
        self.invalidation_count += 1

    def rebuild(self, state: np.ndarray, *, patch_id: str, model_version: str):
        self._set_state(state)
        root = self.coordinator.rebuild(
            self.object_id,
            self._contract(state.shape),
            patch_id=patch_id,
            model_version=model_version,
        )
        descriptor = root.descriptors["matrix"]
        actual = torch.empty(
            descriptor.shape, dtype=torch.float32, device=self.segments.pages.device
        )
        self.segments.read_into(root, descriptor.region, actual)
        if not np.array_equal(actual.cpu().numpy(), state):
            raise AssertionError("Inference invalidation rebuild readback mismatch")
        self.rebuild_count += 1
        self.generations.append(root.generation)
        return root.generation

    def _set_state(self, state):
        if state.dtype != np.float32 or state.ndim != 2:
            raise ValueError("Inference patch replay requires a 2D FP32 matrix")
        if state.shape[1] != self.page_side:
            raise ValueError("Replay matrix width must equal page_side")
        self.current_state = state.copy()

    def close(self):
        if self.object_id in self.segments.active:
            self.segments.drop(self.object_id)
        self.segments.pages.collect()
        if self.segments.pages.records:
            raise RuntimeError("Inference patch replay leaked physical pages")
