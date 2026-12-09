"""Real CUDA smoke test for Runtime-managed PageVersion residency.

Requires CUDA-enabled PyTorch and a working CUDA device. This is a correctness
smoke test, not a benchmark. Published PageVersion views are read-only by
contract; this script only reads the page in a CUDA Stream.
"""

import numpy as np
import torch

from memt_stack.matrix_memory import DevicePool, LayoutDescriptor, MatrixDescriptor, Runtime


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable; use examples.page_residency for CPU validation")
        return

    device = f"cuda:{torch.cuda.current_device()}"
    source = np.arange(16, dtype=np.float32).reshape(4, 4)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=source.shape,
        page_shape=(2, 2),
        layout=LayoutDescriptor("logical-c", (0, 1), 0),
    )

    pool = DevicePool(1024 * 1024, device=device)
    runtime = Runtime(
        working_set_bytes=1024 * 1024,
        device_pool=pool,
        owns_device_pool=True,
    )
    try:
        handle = runtime.create_matrix(descriptor, source)
        replica = handle.prefetch_device_page((0, 0))
        stream = torch.cuda.Stream(device=device)

        lease = handle.lease_device_page((0, 0), owner="cuda-smoke")
        with lease.use_on(stream):
            page = lease.view()
            checksum_tensor = page.sum()
        lease.close(wait=True)
        checksum_value = float(checksum_tensor.item())

        restored = handle.read_device_page((0, 0))
        np.testing.assert_array_equal(restored, source[:2, :2])
        assert checksum_value == float(source[:2, :2].sum())

        print("Device:", device)
        print("Replica:", replica)
        print("CUDA page sum:", checksum_value)
        print("Residency:", runtime.stats().device_residency)
        print("CUDA PAGE RESIDENCY SMOKE PASSED")
    finally:
        runtime.close(wait=True)


if __name__ == "__main__":
    main()
