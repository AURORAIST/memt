import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.matrix_memory_window_provider import (
    MatrixMemoryWindowProvider,
    WindowRequest,
)
from memt_stack.inference.runtime.state_coordination import (
    CostProfile,
    Operation,
    Owner,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.matrix_memory import ResourceBudget, Runtime


def setup(rt, *, cuda=False):
    budgets = {"hbm": 4096}
    quotas = [TenantQuota(t, (("hbm", 2048),)) for t in ("a", "b")]
    c = StateCoordinator(
        budgets, quotas, CostProfile("logical-work", (1,) * 8), quantum=64, max_cost=1024
    )
    return c, MatrixMemoryWindowProvider(rt, c)


def runtime(device="cpu"):
    return Runtime.open(
        device=device,
        budget=ResourceBudget(
            device_bytes=4096,
            host_payload_bytes=16384,
            pinned_bytes=0,
            storage_bytes=4096,
            cached_metadata_entries=1024,
        ),
    )


def request(t="a", seq=0, *, cuda=False, upper=None):
    owner = Owner(
        t,
        "session-" + t,
        "inc",
        f"tx-{seq}",
        "worker",
        "matrix-memory-window",
        "state",
        f"req-{seq}",
    )
    work = (4, 16, 16, 0, 0, 0, 0, 0) if cuda else (4, 0, 0, 32, 0, 0, 0, 0)
    return WindowRequest(
        Operation(owner, f"op-{seq}", "snapshot", "page", upper or work, seq), 64, 4
    )


def test_two_users_real_window_and_exact_work():
    with runtime() as rt:
        c, p = setup(rt)
        values = {t: np.arange(4, dtype=np.float32) for t in ("a", "b")}
        pending = [request("a", 0), request("b", 1)]
        for turn in range(8):

            def execute(op, io):
                assert rt.device_pool.stats().allocated_bytes == 64
                assert c.physical.snapshot()["pools"]["hbm"]["active"] == 64
                x = values[op.owner.tenant]
                io.write(x.tobytes())

                def kernel(lease, stream):
                    view = lease.view("float32", (4,))
                    view[:] += 1

                io.compute(4, kernel)
                return np.frombuffer(io.read(16), dtype=np.float32).copy()

            op, data, cost = p.run(pending, execute, revalidate=lambda op: True)
            t = op.owner.tenant
            np.testing.assert_array_equal(data, values[t] + 1)
            values[t] = data
            assert cost.work == (4, 0, 0, 32, 0, 0, 0, 0)
            assert rt.device_pool.stats().allocated_bytes == 0
            assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
            pending = [q for q in pending if q.operation != op] + [request(t, turn + 2)]
        assert all(np.array_equal(v, np.arange(4, dtype=np.float32) + 4) for v in values.values())
        assert c.snapshot()["service"] == {"a": 144, "b": 144}


def test_kernel_failure_keeps_claim_and_window_until_recovery():
    with runtime() as rt:
        c, p = setup(rt)

        def execute(op, io):
            io.write(bytes(16))

            def fail(lease, stream):
                lease.view("float32", (4,))[:] = 3
                raise RuntimeError("injected")

            io.compute(4, fail)

        with pytest.raises(RuntimeError, match="injected"):
            p.run([request()], execute, revalidate=lambda op: True)
        assert c.snapshot()["frozen"]
        assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] == 64
        assert rt.device_pool.stats().allocated_bytes == 64
        p.close_failed_window()
        assert rt.device_pool.stats().allocated_bytes == 0
        assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] == 64
        assert c.snapshot()["frozen"]


def test_over_bound_transfer_is_rejected_before_write():
    with runtime() as rt:
        c, p = setup(rt)

        def execute(op, io):
            io.write(bytes(16))

        with pytest.raises(RuntimeError, match="exceeds grant work bound"):
            p.run([request(upper=(4, 0, 0, 8, 0, 0, 0, 0))], execute, revalidate=lambda op: True)
        assert c.snapshot()["frozen"]
        p.close_failed_window()


def test_untracked_allocation_rejected():
    with runtime() as rt:
        c, p = setup(rt)
        with rt.device_pool.allocate(1):
            with pytest.raises(RuntimeError, match="untracked"):
                p.run([request()], lambda op, io: None, revalidate=lambda op: True)
        assert c.snapshot()["state"] == "idle"


def test_real_cuda_window():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires real CUDA")
    with runtime("cuda:0") as rt:
        c, p = setup(rt, cuda=True)
        data = np.arange(4, dtype=np.float32)
        stream = torch.cuda.Stream(device=0)

        def execute(op, io):
            io.write(data.tobytes())

            def kernel(lease, active_stream):
                lease.view("float32", (4,)).add_(2)

            io.compute(4, kernel, stream=stream)
            return io.read(16)

        _, result, cost = p.run([request(cuda=True)], execute, revalidate=lambda op: True)
        np.testing.assert_array_equal(np.frombuffer(result, dtype=np.float32), data + 2)
        assert cost.work == (4, 16, 16, 0, 0, 0, 0, 0)
        assert rt.device_pool.stats().allocated_bytes == 0


def test_stale_snapshot_compensates_window_without_work():
    with runtime() as rt:
        c, p = setup(rt)
        calls = []
        with pytest.raises(RuntimeError, match="selection not valid"):
            p.run([request()], lambda op, io: calls.append(op), revalidate=lambda op: False)
        assert not calls
        assert rt.device_pool.stats().allocated_bytes == 0
        assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
        assert c.snapshot()["state"] == "idle"


def test_provider_reuses_protected_window_lifecycle():
    from memt_stack.matrix_memory.planning.batch.completion import ProtectedWindow

    with runtime() as rt:
        c, p = setup(rt)
        before = rt.device_pool.stats().total_allocations

        def execute(op, io):
            assert isinstance(p._window, ProtectedWindow)
            assert p._window.buffer is p._buffer
            io.write(bytes(16))
            return io.read(16)

        _, result, _ = p.run([request()], execute, revalidate=lambda op: True)
        assert result == bytes(16)
        assert rt.device_pool.stats().total_allocations == before + 1
        assert rt.device_pool.stats().allocated_bytes == 0
        assert p._window is None and p._buffer is None
