"""Demonstrate event-aware DeviceBuffer lifetime without CUDA hardware.

ManualDeviceEvent is a deterministic CPU test primitive. It is not a GPU
simulator. The same lease/reap contract is used by TorchCudaBackend with real
CUDA Events when a CUDA-enabled PyTorch build and GPU are available.
"""

from memt_stack.matrix_memory import BytearrayDeviceBackend, DevicePool, ManualDeviceEvent


def main():
    pool = DevicePool(1024, backend=BytearrayDeviceBackend(), alignment=1)
    buffer = pool.allocate(256, owner="example-kernel")
    lease = buffer.lease()

    # Model work submitted to two independent streams. The second stream waits
    # on the first stream's event before it uses the same allocation.
    event_a = ManualDeviceEvent()
    lease.track_event(event_a)
    lease.wait_on("stream-b")
    event_b = ManualDeviceEvent()
    lease.track_event(event_b)

    # Owner requests release, but the allocation remains unavailable while the
    # lease/events are still outstanding.
    buffer.close()
    lease.close()
    before = pool.stats()
    print("Before completion:", before)
    assert before.allocated_bytes == 256
    assert before.deferred_release_allocations == 1

    event_a.set_complete()
    first_reap = pool.reap()
    print("After stream A:", first_reap)
    assert first_reap.pending_leases == 1
    assert pool.stats().allocated_bytes == 256

    event_b.set_complete()
    final_reap = pool.reap()
    print("After stream B:", final_reap)
    assert final_reap.released_allocations == 1
    assert pool.stats().allocated_bytes == 0

    pool.close()
    print("DEVICE LEASE EXAMPLE PASSED")


if __name__ == "__main__":
    main()
