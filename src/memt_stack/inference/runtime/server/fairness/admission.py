"""HTTP admission: FIFO within a tenant, round robin across tenants.

The quantum is one complete generation, including the worker retirement fence.
An aged head takes the next free quantum. Cancellation/timeout removes queued
work without consuming a permit. The worker never blocks on this queue.
"""

import asyncio
import re
from collections import Counter, deque
from time import monotonic

from memt_stack.inference.protocol import CapacityError


def normalized_service_gap(served):
    """Max-minus-min service count divided by total service.

    Zero means every tenant that received service got the same count. The
    normalized form stays comparable across 2/4/8-tenant runs.
    """
    counts = [value for value in served.values() if value]
    total = sum(counts)
    if not counts or total <= 0:
        return 0.0
    return (max(counts) - min(counts)) / total


def blocked_report(waits):
    """Latency of admitted work: total, mean and share that actually waited."""
    durations = [float(seconds) for _, seconds in waits]
    total = sum(durations)
    count = len(durations)
    return {
        "blocked_time_seconds": total,
        "blocked_time_mean_seconds": total / count if count else 0.0,
        "blocked_coverage": (
            sum(seconds > 0 for seconds in durations) / count if count else 0.0
        ),
    }


_TENANT_LABEL = re.compile(r'tenant="([^"]+)"')


def tenant_counter(snapshot, name):
    """Extract tenant-labelled counter values from a parsed metrics snapshot.

    ``/memt/metrics`` returns ``name{tenant="a"}`` keys (rank label stripped),
    so the aggregate series without labels is ignored here.
    """
    values = {}
    for key, value in snapshot.items():
        if not (key == name or key.startswith(name + "{")):
            continue
        match = _TENANT_LABEL.search(key)
        if match is None:
            continue
        values[match.group(1)] = values.get(match.group(1), 0.0) + float(value)
    return values


def fairness_report(before, after, *, sessions_by_tenant=None):
    """Compress two admission snapshots into one verifiable U7 window.

    HTTP wall-clock latency alone cannot show tenant fairness; this report
    differences the per-tenant served counters and pairs them with the
    admission gauges. When the probe knows how many sessions each tenant
    owns, the gap is also normalized per session so a tenant with more
    sessions is not mistaken for unfair service. ``passed`` only claims
    that both tenants received service, the gap is bounded and the queue
    drained.
    """
    served_before = tenant_counter(before, "memt_fair_served_total")
    served_after = tenant_counter(after, "memt_fair_served_total")
    timeouts_before = tenant_counter(before, "memt_fair_timeout_total")
    timeouts_after = tenant_counter(after, "memt_fair_timeout_total")
    tenants = sorted(set(served_after) | set(timeouts_after))
    served = {
        tenant: served_after.get(tenant, 0.0) - served_before.get(tenant, 0.0)
        for tenant in tenants
    }
    timeouts = {
        tenant: timeouts_after.get(tenant, 0.0) - timeouts_before.get(tenant, 0.0)
        for tenant in tenants
    }
    total = sum(served.values())
    observed_gap = normalized_service_gap(served)
    per_session_gap = None
    if sessions_by_tenant:
        sessions = {
            tenant: int(count)
            for tenant, count in sessions_by_tenant.items()
            if int(count) > 0
        }
        per_session = {
            tenant: served[tenant] / sessions[tenant]
            for tenant in tenants
            if tenant in sessions
        }
        if len(per_session) == len(tenants) and per_session:
            per_session_gap = normalized_service_gap(per_session)
    blocked_before = float(before.get("memt_fair_blocked_time_seconds", 0.0) or 0.0)
    blocked_after = float(after.get("memt_fair_blocked_time_seconds", 0.0) or 0.0)
    report = {
        "served_by_tenant": served,
        "timeouts_by_tenant": timeouts,
        "total_served": total,
        "normalized_service_gap": after.get("memt_fair_normalized_service_gap"),
        "normalized_service_gap_observed": observed_gap,
        "blocked_time_seconds_observed": max(0.0, blocked_after - blocked_before),
        "blocked_coverage": after.get("memt_fair_blocked_coverage"),
        "peak_active": after.get("memt_fair_peak_active"),
        "peak_competing_tenants": after.get("memt_fair_peak_competing_tenants"),
        "queued": after.get("memt_fair_queued"),
        "active": after.get("memt_fair_active"),
        "drained": (
            after.get("memt_fair_active") == 0 and after.get("memt_fair_queued") == 0
        ),
    }
    if sessions_by_tenant:
        report["sessions_by_tenant"] = sessions_by_tenant
        report["normalized_service_gap_per_session"] = per_session_gap
    gap = per_session_gap if per_session_gap is not None else observed_gap
    report["passed"] = (
        len(tenants) >= 2
        and total > 0
        and all(value > 0 for value in served.values())
        and gap <= 0.1
        and report["drained"]
    )
    return report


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
            fairness=dict(
                normalized_service_gap=normalized_service_gap(self.served),
                **blocked_report(self.waits),
            ),
        )
