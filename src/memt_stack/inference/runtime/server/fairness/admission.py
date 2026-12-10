"""HTTP admission: FIFO within a tenant, round robin across tenants.

The quantum is one complete generation, including the worker retirement fence.
An aged head takes the next free quantum. Cancellation/timeout removes queued
work without consuming a permit. The worker never blocks on this queue.
"""

import asyncio
from collections import Counter, deque
from time import monotonic

from memt_stack.inference.protocol import CapacityError


class FairAdmission:
    def __init__(
        self,
        *,
        capacity=1,
        timeout=30.0,
        aging=1.0,
        clock=monotonic,
        max_per_tenant=64,
        max_pending=4096,
    ):
        if type(capacity) is not int or capacity < 1 or timeout <= 0 or aging <= 0:
            raise ValueError("Admission requires positive capacity and deadlines")
        self.capacity, self.timeout, self.aging = capacity, timeout, aging
        self.clock = clock
        if any(
            type(value) is not int or value < 1
            for value in (max_per_tenant, max_pending)
        ):
            raise ValueError("Admission queues require positive finite limits")
        self.max_per_tenant, self.max_pending = max_per_tenant, max_pending
        self.queues, self.rotation = {}, deque()
        self.active = set()
        self.peak_active = 0
        self.last_tenant = None
        self.served, self.timeouts = Counter(), Counter()
        self.waits = deque(maxlen=4096)

    async def acquire(self, tenant):
        if (
            len(self.queues.get(tenant, ())) >= self.max_per_tenant
            or sum(map(len, self.queues.values())) >= self.max_pending
        ):
            raise CapacityError("Tenant admission queue is full")
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        entry = (self.clock(), future)
        if tenant not in self.queues:
            self.queues[tenant] = deque()
            self.rotation.append(tenant)
        self.queues[tenant].append(entry)
        loop.call_soon(self._dispatch)
        try:
            return await asyncio.wait_for(asyncio.shield(future), self.timeout)
        except BaseException as error:
            if future.done() and not future.cancelled():
                self.release(future.result())
            else:
                future.cancel()
                queue = self.queues.get(tenant)
                if queue is not None:
                    queue.remove(entry)
                    if not queue:
                        self._remove(tenant)
            if isinstance(error, TimeoutError):
                self.timeouts[tenant] += 1
            raise

    def _remove(self, tenant):
        del self.queues[tenant]
        self.rotation.remove(tenant)

    def _dispatch(self):
        while self.queues and len(self.active) < self.capacity:
            oldest = min(self.queues, key=lambda t: self.queues[t][0][0])
            if self.clock() - self.queues[oldest][0][0] >= self.aging:
                tenant = oldest
            else:
                if len(self.rotation) > 1 and self.rotation[0] == self.last_tenant:
                    self.rotation.rotate(-1)
                tenant = self.rotation[0]
            started, future = self.queues[tenant].popleft()
            if self.queues[tenant]:
                self.rotation.remove(tenant)
                self.rotation.append(tenant)
            else:
                self._remove(tenant)
            self.last_tenant = tenant
            permit = object()
            self.active.add(permit)
            self.peak_active = max(self.peak_active, len(self.active))
            self.served[tenant] += 1
            self.waits.append((tenant, self.clock() - started))
            future.set_result(permit)

    def release(self, permit):
        if permit not in self.active:
            raise RuntimeError("Unknown or already released admission permit")
        self.active.remove(permit)
        self._dispatch()

    def snapshot(self):
        return dict(
            active=len(self.active),
            peak_active=self.peak_active,
            queued=sum(map(len, self.queues.values())),
            served=dict(self.served),
            timeouts=dict(self.timeouts),
            waits=list(self.waits),
        )
