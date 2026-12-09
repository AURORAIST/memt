"""FIFO per tenant and round robin between tenants at HTTP admission.

The quantum is one complete generation, including the worker retirement fence.
An aged head takes the next free quantum. Cancellation/timeout removes queued
work without consuming a permit. The worker never blocks on this queue.
"""

import asyncio
from collections import Counter, deque
from functools import wraps
from time import monotonic

from memt_stack.inference.protocol import CapacityError, SessionError, is_memt_rid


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


class TenantReadyScheduler:
    """FIFO within each tenant, round-robin across tenants at SGLang admission.

    Only admitted requests count as service. A blocked head yields the next
    selection attempt without losing FIFO position within its own tenant.
    """

    def __init__(self, *, max_candidates=4096):
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        self.max_candidates = max_candidates
        self.last_tenant = None
        self.rotation = deque()
        self._known_tenants = set()
        self.scheduled = Counter()
        self.peak_waiting_requests = 0
        self.peak_waiting_tenants = 0
        self.peak_competing_tenants = 0

    def observe(self, requests, tenant_for, *, running=()):
        owners = [tenant_for(req) for req in requests]
        valid = [tenant for tenant in owners if isinstance(tenant, str) and tenant]
        self.peak_waiting_requests = max(self.peak_waiting_requests, len(valid))
        self.peak_waiting_tenants = max(self.peak_waiting_tenants, len(set(valid)))
        active = set(valid)
        if valid:
            active.update(tenant for tenant in map(tenant_for, running)
                          if isinstance(tenant, str) and tenant)
        self.peak_competing_tenants = max(self.peak_competing_tenants, len(active))

    def select(self, requests, tenant_for):
        if not callable(tenant_for):
            raise TypeError("tenant_for must be callable")
        grouped = {}
        for request in list(requests)[: self.max_candidates]:
            if not is_memt_rid(getattr(request, "rid", None)):
                continue
            tenant = tenant_for(request)
            if isinstance(tenant, str) and tenant:
                grouped.setdefault(tenant, []).append(request)
                if tenant not in self._known_tenants:
                    self.rotation.append(tenant)
                    self._known_tenants.add(tenant)
        # Retain a bounded tenant ring across temporarily empty queues. Prune
        # inactive identities first so an absent tenant cannot reset the turn.
        while len(self.rotation) > self.max_candidates:
            removable = next(
                (tenant for tenant in self.rotation if tenant not in grouped),
                self.rotation[0],
            )
            self.rotation.remove(removable)
            self._known_tenants.remove(removable)
        if not grouped:
            return None
        if self.last_tenant in self._known_tenants:
            start = self.rotation.index(self.last_tenant)
            tenant = next(
                self.rotation[(start + offset) % len(self.rotation)]
                for offset in range(1, len(self.rotation) + 1)
                if self.rotation[(start + offset) % len(self.rotation)] in grouped
            )
        else:
            tenant = next(tenant for tenant in self.rotation if tenant in grouped)
        return tenant, grouped[tenant][0]

    def select_batch(self, requests, tenant_for, limit):
        """Offer at most one FIFO head per tenant; no service charged yet."""
        if type(limit) is not int or limit < 0:
            raise ValueError("Invalid ready batch limit")
        cursor = self.last_tenant
        remaining = list(requests)
        selected = []
        try:
            while len(selected) < limit:
                choice = self.select(remaining, tenant_for)
                if choice is None:
                    break
                tenant, req = choice
                selected.append((tenant, req))
                self.last_tenant = tenant
                remaining = [item for item in remaining if tenant_for(item) != tenant]
            return selected
        finally:
            self.last_tenant = cursor

    def mark_scheduled(self, tenant):
        if not isinstance(tenant, str) or not tenant:
            raise ValueError("scheduled tenant identity is required")
        self.last_tenant = tenant
        self.scheduled[tenant] += 1

    def mark_deferred(self, tenant):
        """Yield this selection turn without charging a service quantum."""
        if not isinstance(tenant, str) or not tenant:
            raise ValueError("deferred tenant identity is required")
        self.last_tenant = tenant

    def snapshot(self):
        return {
            "last_tenant": self.last_tenant,
            "scheduled": dict(self.scheduled),
            "peak_waiting_requests": self.peak_waiting_requests,
            "peak_waiting_tenants": self.peak_waiting_tenants,
            "peak_competing_tenants": self.peak_competing_tenants,
        }


def install_tenant_ready_scheduler(scheduler_class):
    """Wrap SGLang's pinned prefill admission boundary for coordinated mode.

    Serial mode offers one request. Opt-in batch mode offers independent
    tenant heads within the running request limit. SGLang remains responsible
    for actual token admission and may choose a strict subset.
    """
    original = scheduler_class.get_new_batch_prefill
    if getattr(original, "_memt_tenant_ready", False):
        return

    @wraps(original)
    def get_new_batch_prefill(self, running_batch):
        worker = getattr(self, "tp_worker", None)
        runner = getattr(worker, "model_runner", None)
        model = getattr(runner, "model", None)
        runtime = getattr(model, "memt_runtime", None)
        if runtime is None or not getattr(runtime, "coordinated_native", False):
            return original(self, running_batch)

        ready = getattr(self, "_memt_tenant_ready_scheduler", None)
        if ready is None:
            ready = TenantReadyScheduler()
            self._memt_tenant_ready_scheduler = ready
        runtime._tenant_ready_scheduler = ready

        waiting = list(self.waiting_queue)
        memt = [req for req in waiting if is_memt_rid(getattr(req, "rid", None))]
        if not memt:
            return original(self, running_batch)
        non_memt = [req for req in waiting if not is_memt_rid(getattr(req, "rid", None))]

        def restore(deferred):
            # Keep the original order of all surviving requests (including a
            # selected but unadmitted head), without resurrecting admitted ones.
            remaining = {id(req): req for req in (*self.waiting_queue, *deferred)}
            restored = []
            for req in waiting:
                if id(req) in remaining:
                    restored.append(remaining.pop(id(req)))
            restored.extend(remaining.values())
            self.waiting_queue = restored

        def live(req):
            finished = getattr(req, "finished", False)
            return not (finished() if callable(finished) else bool(finished))

        def running_memory_count():
            return sum(is_memt_rid(getattr(req, "rid", None)) and live(req)
                       for req in getattr(running_batch, "reqs", ()))

        def tenant_for(req):
            prepared = runtime.worker_sessions.requests.get(req.rid)
            if prepared is None or prepared.complete:
                return None
            try:
                record = runtime.worker_sessions.states.inspect(prepared.state_handle)
            except (KeyError, SessionError, ValueError):
                return None
            return record.tenant_id

        running = [req for req in getattr(running_batch, "reqs", ())
                   if is_memt_rid(getattr(req, "rid", None)) and live(req)]
        chunked = getattr(self, "chunked_req", None)
        if (chunked is not None and is_memt_rid(getattr(chunked, "rid", None))
                and live(chunked) and all(req is not chunked for req in running)):
            running.append(chunked)
        ready.observe(memt, tenant_for, running=running)
        batched = getattr(runtime, "coordinated_batch", False)
        if batched:
            limit = runtime.coordinated_max_running_requests
            occupied = {id(req) for req in getattr(running_batch, "reqs", ()) if live(req)}
            chunked = getattr(self, "chunked_req", None)
            if chunked is not None and live(chunked):
                occupied.add(id(chunked))
            choices = ready.select_batch(memt, tenant_for, max(0, limit - len(occupied)))
        elif running_memory_count():
            choices = []
        else:
            selected = ready.select(memt, tenant_for)
            choices = [] if selected is None else [selected]

        selected_ids = {id(req) for _, req in choices}
        deferred = [req for req in memt if id(req) not in selected_ids]
        self.waiting_queue = non_memt + [req for _, req in choices]
        try:
            result = original(self, running_batch)
        finally:
            restore(deferred)

        batch = getattr(result, "batch_to_run", None)
        admitted = {id(req) for req in getattr(batch, "reqs", ())}
        for tenant, req in choices:
            if id(req) in admitted:
                ready.mark_scheduled(tenant)
                runtime.metrics.increment("memt_ready_selected_total", tenant=tenant)
            else:
                ready.mark_deferred(tenant)
                runtime.metrics.increment("memt_ready_deferred_total", tenant=tenant)
        return result

    get_new_batch_prefill._memt_tenant_ready = True
    scheduler_class.get_new_batch_prefill = get_new_batch_prefill
