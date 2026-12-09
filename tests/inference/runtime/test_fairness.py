"""Admission queue guarantees under continuous and long-running tenants."""

import asyncio

import pytest

from memt_stack.inference.runtime.server.fairness import FairAdmission


def test_per_tenant_fifo_and_round_robin_prevent_large_tenant_starvation():
    async def scenario():
        queue = FairAdmission(timeout=1)
        first = await queue.acquire("big")
        jobs = [
            (t, i, asyncio.create_task(queue.acquire(t)))
            for t, i in [("big", 1), ("big", 2), ("small", 1), ("small", 2), ("big", 3)]
        ]
        await asyncio.sleep(0)
        order = []
        for _ in range(len(jobs)):
            queue.release(first)
            done, _ = await asyncio.wait(
                [j[2] for j in jobs], return_when=asyncio.FIRST_COMPLETED
            )
            selected = next(j for j in jobs if j[2] in done)
            jobs.remove(selected)
            order.append(selected[:2])
            first = selected[2].result()
        queue.release(first)
        assert order == [("small", 1), ("big", 1), ("small", 2), ("big", 2), ("big", 3)]
        assert queue.snapshot()["queued"] == queue.snapshot()["active"] == 0

    asyncio.run(scenario())


def test_timeout_and_cancel_return_every_permit():
    async def scenario():
        queue = FairAdmission(timeout=0.02)
        first = await queue.acquire("a")
        with pytest.raises(TimeoutError):
            await queue.acquire("b")
        cancelled = asyncio.create_task(queue.acquire("c"))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        queue.release(first)
        assert not queue.queues and not queue.active
        assert queue.timeouts["b"] == 1

    asyncio.run(scenario())


def test_aging_promotes_oldest_head_at_next_safe_boundary():
    async def scenario():
        time = [0.0]
        queue = FairAdmission(timeout=1, aging=1, clock=lambda: time[0])
        first = await queue.acquire("a")
        old = asyncio.create_task(queue.acquire("a"))
        await asyncio.sleep(0)
        time[0] = 2
        young = asyncio.create_task(queue.acquire("b"))
        await asyncio.sleep(0)
        queue.release(first)
        permit = await old
        assert not young.done()
        queue.release(permit)
        queue.release(await young)

    asyncio.run(scenario())


def test_large_tenant_cannot_consume_other_tenants_queue_slots():
    from memt_stack.inference.protocol import CapacityError

    async def scenario():
        queue = FairAdmission(timeout=1, max_per_tenant=2)
        active = await queue.acquire("big")
        big = [asyncio.create_task(queue.acquire("big")) for _ in range(2)]
        await asyncio.sleep(0)
        with pytest.raises(CapacityError):
            await queue.acquire("big")
        small = asyncio.create_task(queue.acquire("small"))
        await asyncio.sleep(0)
        queue.release(active)
        queue.release(await small)
        for job in big:
            queue.release(await job)
        assert not queue.queues and not queue.active

    asyncio.run(scenario())
