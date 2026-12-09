"""Require real pinned memory and exact CPU/GPU copies of a local Qwen3.5 bundle.

This R1 diagnostic does not start a server or attach HostStatePool to sessions.
It deliberately blocks transfers; asynchronous migration is a separate stage.
"""

import argparse
import json
from pathlib import Path

import torch

from memt_stack.inference.models.qwen35.config import parse_memory_config
from memt_stack.inference.runtime.state.copy import (
    copy_device_to_host,
    copy_host_to_device,
    copy_host_to_host,
)
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig


def run(checkpoint, *, capacity, max_bytes, reserve_bytes):
    if not torch.cuda.is_available():
        raise RuntimeError("R1 hardware verification requires a CUDA device")
    torch.set_num_threads(4)
    geometry = parse_memory_config(json.loads((checkpoint / "config.json").read_text()))
    shapes = geometry.state_shapes
    state_bytes = state_bytes_per_session(shapes)
    host = HostStatePool(
        shapes, config=HostPoolConfig(capacity, max_bytes, reserve_bytes)
    )
    clone = HostStatePool(shapes, config=HostPoolConfig(1, state_bytes, reserve_bytes))
    device = StatePool(
        shapes, max_sessions_per_rank=2, max_inflight_commits_per_rank=1, device="cuda"
    )
    # Different source/destination slot IDs exercise bundle addressing.
    gpu_leases = [device.take_slot() for _ in range(device.capacity)]
    gpu_lease = gpu_leases[-1]
    host_leases = [host.take_slot() for _ in range(capacity)]
    host_lease = host_leases[-1]
    clone_lease = clone.take_slot()
    generator = torch.Generator().manual_seed(42)
    expected = {}
    for layer, shape in shapes.items():
        expected[layer] = torch.randn(shape, generator=generator)
        device.storage[layer][gpu_lease.slot_id].copy_(expected[layer])
    copy_device_to_host(device, gpu_lease, host, host_lease)
    checks = []
    for layer in shapes:
        if not torch.equal(host.storage[layer][host_lease.slot_id], expected[layer]):
            raise RuntimeError(f"D2H mismatch in layer {layer}")
        checks.append({"direction": "d2h", "layer": layer, "exact": True})
    copy_host_to_host(host, host_lease, clone, clone_lease)
    host.zero_slot(host_lease)
    for layer in shapes:
        if not torch.equal(clone.storage[layer][clone_lease.slot_id], expected[layer]):
            raise RuntimeError(f"Host clone mismatch in layer {layer}")
        checks.append({"direction": "host_clone", "layer": layer, "exact": True})
    device.zero_slot(gpu_lease)
    copy_host_to_device(clone, clone_lease, device, gpu_lease)
    for layer in shapes:
        if not torch.equal(
            device.storage[layer][gpu_lease.slot_id].cpu(), expected[layer]
        ):
            raise RuntimeError(f"H2D mismatch in layer {layer}")
        checks.append({"direction": "h2d", "layer": layer, "exact": True})
    if not all(t.is_pinned() for pool in (host, clone) for t in pool.storage.values()):
        raise RuntimeError("Host pool is not pinned")
    clone.return_slot(clone_lease)
    for lease in host_leases:
        host.return_slot(lease)
    for lease in gpu_leases:
        device.return_slot(lease)
    torch.cuda.synchronize()
    if (host.free_slots, clone.free_slots, device.free_slots) != (
        capacity,
        1,
        device.capacity,
    ):
        raise RuntimeError("Slot leaked after synchronous copies")
    return {
        "passed": True,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "checkpoint": str(checkpoint.resolve()),
        "state_bytes": state_bytes,
        "host_capacity": capacity,
        "host_pool_bytes": host.nbytes,
        "clone_pool_bytes": clone.nbytes,
        "pinned": True,
        "budget": {
            "max_bytes": max_bytes,
            "reserve_bytes": reserve_bytes,
            "available_bytes": host.budget.memory.available_bytes,
            "memlock_soft": host.budget.memory.memlock_soft,
            "memlock_hard": host.budget.memory.memlock_hard,
        },
        "checks": checks,
        "all_slots_reclaimed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=3)
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--reserve-bytes", type=int, default=1 << 30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        result = run(
            args.checkpoint,
            capacity=args.capacity,
            max_bytes=args.max_bytes,
            reserve_bytes=args.reserve_bytes,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Passed: {len(result['checks'])} exact checks with real pinned FP32 storage")


if __name__ == "__main__":
    main()
