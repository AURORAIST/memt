"""Require exact asynchronous transfers of a complete local Qwen3.5 state bundle."""

import argparse
import json
from pathlib import Path

import torch

from memt_stack.inference.models.qwen35.config import parse_memory_config
from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.transfer import StateTransferEngine
from memt_stack.inference.runtime.state.transitions import (
    begin_write,
    complete_write,
    drop_gpu_copy,
)
from memt_stack.inference.runtime.state.types import ResidencyStatus, StateHandle, StateRecord
from memt_stack.inference.runtime.state.versions import residency_status


def run(checkpoint, *, capacity, max_bytes):
    if not torch.cuda.is_available():
        raise RuntimeError("Asynchronous transfer verification requires CUDA")
    torch.set_num_threads(4)
    shapes = parse_memory_config(
        json.loads((checkpoint / "config.json").read_text())
    ).state_shapes
    host = HostStatePool(shapes, config=HostPoolConfig(capacity, max_bytes))
    gpu = StatePool(
        shapes, max_sessions_per_rank=2, max_inflight_commits_per_rank=1, device="cuda"
    )
    gpu_leases = [gpu.take_slot() for _ in range(gpu.capacity)]
    host_leases = [host.take_slot() for _ in range(capacity)]
    gpu_lease, host_lease = gpu_leases[-1], host_leases[-1]
    record = StateRecord(StateHandle(0), gpu_slot=gpu_lease, gpu_version=0)
    generator = torch.Generator().manual_seed(42)
    expected = {
        layer: torch.randn(shape, generator=generator)
        for layer, shape in shapes.items()
    }
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    write = begin_write(record)
    ready = torch.cuda.Event()
    with torch.cuda.stream(producer):
        for layer, tensor in gpu.storage.items():
            tensor[gpu_lease.slot_id].copy_(expected[layer])
        ready.record()
    complete_write(record, write)
    checks, protected = [], 0
    with StateTransferEngine() as engine:
        d2h = engine.submit_d2h(record, gpu, host, host_lease, wait_events=(ready,))
        for pool, lease in ((gpu, gpu_lease), (host, host_lease)):
            try:
                pool.return_slot(lease)
            except SessionError:
                protected += 1
            else:
                raise RuntimeError("Transfer allowed early slot reuse")
        if record.host_version is not None:
            raise RuntimeError("Host version published before event confirmation")
        engine.wait(d2h)
        for layer in shapes:
            if not torch.equal(
                host.storage[layer][host_lease.slot_id], expected[layer]
            ):
                raise RuntimeError(f"D2H mismatch at layer {layer}")
            checks.append(dict(direction="d2h", layer=layer, exact=True))
        old = drop_gpu_copy(record)
        gpu.return_slot(old)
        fresh = gpu.take_slot()
        if fresh.slot_id != old.slot_id or fresh.generation <= old.generation:
            raise RuntimeError("GPU generation did not advance on reuse")
        gpu_leases[-1] = fresh
        h2d = engine.submit_h2d(record, host, gpu, fresh, consumer_stream=consumer)
        operation = record.pending
        engine.poll(d2h)
        if record.pending != operation:
            raise RuntimeError("Old ticket changed the new operation")
        with torch.cuda.stream(consumer):
            observed = {
                layer: tensor[fresh.slot_id].clone()
                for layer, tensor in gpu.storage.items()
            }
        # R3 guards DMA; consumer lifetime is separately fenced (R4 adds pins).
        consumer.synchronize()
        for layer in shapes:
            if not torch.equal(observed[layer].cpu(), expected[layer]):
                raise RuntimeError(f"H2D/consumer dependency mismatch at layer {layer}")
            checks.append(dict(direction="h2d_consumer", layer=layer, exact=True))
        if record.gpu_version is not None:
            raise RuntimeError("GPU version published before explicit confirmation")
        engine.wait(h2d)
        if residency_status(record) != ResidencyStatus.GPU_CLEAN:
            raise RuntimeError("Copies did not converge to the latest version")
    for lease in gpu_leases:
        gpu.return_slot(lease)
    for lease in host_leases:
        host.return_slot(lease)
    torch.cuda.current_stream().synchronize()
    if gpu.free_slots != gpu.capacity or host.free_slots != capacity:
        raise RuntimeError("Transfer leaked slots")
    return dict(
        passed=True,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        checkpoint=str(checkpoint.resolve()),
        host_pool_bytes=host.nbytes,
        checks=checks,
        protected_release_attempts=protected,
        gpu_slot_generation=[old.generation, fresh.generation],
        versions=dict(
            content=record.content_version,
            host=record.host_version,
            gpu=record.gpu_version,
        ),
        all_slots_reclaimed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=3)
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        result = run(args.checkpoint, capacity=args.capacity, max_bytes=args.max_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Passed: {len(result['checks'])} exact asynchronous bundle checks")


if __name__ == "__main__":
    main()
