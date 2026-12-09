"""Optional real-CUDA smoke test for DeviceLease and stream event ordering.

Run only on a machine with CUDA-enabled PyTorch and an available CUDA device:
    python -m examples.device_lease_cuda
"""

import torch

from memt_stack.matrix_memory import DevicePool


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable; run on a CUDA-enabled GPU host")
        return

    device = torch.device("cuda:0")
    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    pool = DevicePool(4096, device=str(device), alignment=256)
    buffer = pool.allocate(4096, owner="cuda-event-smoke")
    lease = buffer.lease(owner="two-stream-smoke")
    result = torch.empty((1024,), dtype=torch.float32, device=device)

    try:
        with torch.cuda.stream(stream_a):
            with lease.use_on(stream_a):
                source = lease.view("float32", (1024,))
                source.fill_(2.0)

        # Insert a stream dependency on the event recorded at the end of stream A.
        lease.wait_on(stream_b)
        with torch.cuda.stream(stream_b):
            with lease.use_on(stream_b):
                consumer = lease.view("float32", (1024,))
                consumer.mul_(3.0)
                result.copy_(consumer, non_blocking=True)

        # Request release before waiting. Event completion, not Python return,
        # determines when the suballocation may be reused.
        lease.close()
        buffer.close()
        report = pool.reap(wait=True)
        assert report.released_allocations == 1, report
        assert pool.stats().allocated_bytes == 0
        assert torch.all(result.cpu() == 6.0).item()
        print("CUDA DEVICE LEASE SMOKE PASSED")
        print("Reap report:", report)
        print("Pool stats:", pool.stats())
    finally:
        if not lease.closed:
            lease.close(wait=True)
        if not buffer.closed:
            buffer.close()
        pool.close(wait=True)


if __name__ == "__main__":
    main()
