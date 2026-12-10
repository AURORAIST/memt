"""统一资源事件 Schema 与分层记账。

设计约束：

* 只观测，不改变调度策略；所有记录都是 O(1) 聚合，事件日志有界。
* 时间戳统一使用单调时钟（纳秒），序号全局单调递增，便于跨层级对齐。
* 分层（HBM / Host / SSD）分别记录分配字节、峰值、占用字节纳秒
  （byte-seconds 的纳秒版本）与搬运字节。
* 逻辑资源（Page / Tile）与物理分配分开：``physical=False`` 的分配只计入
  事务/资源成本，不重复计入层级的物理占用。
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from threading import RLock
from time import monotonic_ns

SCHEMA_VERSION = 1

TIERS = ("hbm", "host", "ssd")
KINDS = ("alloc", "free", "transfer", "kernel", "transaction", "commit", "abort")
RESOURCE_KINDS = ("page", "tile", "window", "staging", "resident", "candidate", "backing")
DIRECTIONS = ("h2d", "d2h", "spill", "restore")

_TRANSFER_DIRECTIONS = {
    ("host", "hbm"): "h2d",
    ("hbm", "host"): "d2h",
    ("host", "ssd"): "spill",
    ("ssd", "host"): "restore",
}


def _quantity(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _optional_tier(value, name):
    if value is not None and value not in TIERS:
        raise ValueError(f"invalid {name} {value!r}")
    return value


def _optional_text(value, name):
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(f"{name} must be a nonempty string or None")
    return value


@dataclass(frozen=True)
class ResourceEvent:
    """一条不可变资源事件；字段语义由 ``kind`` 决定。"""

    seq: int
    kind: str
    timestamp_ns: int
    tier: str | None = None
    resource: str | None = None
    identity: str | None = None
    tenant: str | None = None
    session: str | None = None
    transaction: str | None = None
    nbytes: int = 0
    source_tier: str | None = None
    target_tier: str | None = None
    direction: str | None = None
    duration_ns: int = 0
    status: str = "completed"
    detail: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self):
        _quantity(self.seq, "seq")
        _quantity(self.timestamp_ns, "timestamp_ns")
        _quantity(self.nbytes, "nbytes")
        _quantity(self.duration_ns, "duration_ns")
        if self.kind not in KINDS:
            raise ValueError(f"invalid event kind {self.kind!r}")
        _optional_tier(self.tier, "tier")
        _optional_tier(self.source_tier, "source_tier")
        _optional_tier(self.target_tier, "target_tier")
        if self.resource is not None and self.resource not in RESOURCE_KINDS:
            raise ValueError(f"invalid resource {self.resource!r}")
        _optional_text(self.identity, "identity")
        _optional_text(self.tenant, "tenant")
        _optional_text(self.session, "session")
        _optional_text(self.transaction, "transaction")
        _optional_text(self.status, "status")
        if self.direction is not None and self.direction not in DIRECTIONS:
            raise ValueError(f"invalid direction {self.direction!r}")
        if self.kind in ("alloc", "free"):
            if self.tier is None or self.identity is None:
                raise ValueError("alloc/free events require tier and identity")
            if self.kind == "alloc" and self.resource is None:
                raise ValueError("alloc events require a resource kind")
        if self.kind == "transfer":
            if self.source_tier is None or self.target_tier is None:
                raise ValueError("transfer events require source and target tier")
            if self.source_tier == self.target_tier:
                raise ValueError("transfer tiers must differ")
        if self.kind in ("transaction", "commit", "abort") and self.transaction is None:
            raise ValueError("transaction events require a transaction identity")
        object.__setattr__(self, "detail", _normalize_detail(self.detail))

    def to_dict(self):
        return {
            "schema_version": SCHEMA_VERSION,
            "seq": self.seq,
            "kind": self.kind,
            "timestamp_ns": self.timestamp_ns,
            "tier": self.tier,
            "resource": self.resource,
            "identity": self.identity,
            "tenant": self.tenant,
            "session": self.session,
            "transaction": self.transaction,
            "nbytes": self.nbytes,
            "source_tier": self.source_tier,
            "target_tier": self.target_tier,
            "direction": self.direction,
            "duration_ns": self.duration_ns,
            "status": self.status,
            "detail": [list(item) for item in self.detail],
        }

    @classmethod
    def from_dict(cls, data):
        """反序列化并重新校验，拒绝跨版本或损坏的字段。"""
        if not isinstance(data, dict):
            raise TypeError("event payload must be a mapping")
        if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
            raise ValueError("unsupported resource event schema version")
        detail = tuple(tuple(item) for item in data.get("detail", ()))
        return cls(
            seq=data["seq"],
            kind=data["kind"],
            timestamp_ns=data["timestamp_ns"],
            tier=data.get("tier"),
            resource=data.get("resource"),
            identity=data.get("identity"),
            tenant=data.get("tenant"),
            session=data.get("session"),
            transaction=data.get("transaction"),
            nbytes=data.get("nbytes", 0),
            source_tier=data.get("source_tier"),
            target_tier=data.get("target_tier"),
            direction=data.get("direction"),
            duration_ns=data.get("duration_ns", 0),
            status=data.get("status", "completed"),
            detail=detail,
        )


def _normalize_detail(detail):
    normalized = []
    for item in detail:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("detail entries must be (key, value) pairs")
        key, value = item
        if not isinstance(key, str) or not key:
            raise ValueError("detail keys must be nonempty strings")
        normalized.append((key, str(value)))
    return tuple(normalized)


@dataclass
class TierSnapshot:
    current_bytes: int = 0
    peak_bytes: int = 0
    allocated_bytes: int = 0
    freed_bytes: int = 0
    closed_byte_ns: int = 0
    transferred_in_bytes: int = 0
    transferred_out_bytes: int = 0
    transfers_in: int = 0
    transfers_out: int = 0


@dataclass
class _Cost:
    """事务 / 租户 / 会话 / 具体资源的成本聚合。"""

    tenant: str | None = None
    session: str | None = None
    transaction: str | None = None
    status: str = "open"
    started_ns: int = 0
    ended_ns: int = 0
    allocated_bytes: int = 0
    freed_bytes: int = 0
    live_bytes: int = 0
    peak_bytes: int = 0
    byte_ns: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    kernel_ns: int = 0
    allocations: int = 0
    frees: int = 0
    transfers: int = 0
    pages: int = 0
    tiles: int = 0

    def to_dict(self):
        return {
            "tenant": self.tenant,
            "session": self.session,
            "transaction": self.transaction,
            "status": self.status,
            "started_ns": self.started_ns,
            "ended_ns": self.ended_ns,
            "span_ns": max(0, self.ended_ns - self.started_ns),
            "allocated_bytes": self.allocated_bytes,
            "freed_bytes": self.freed_bytes,
            "live_bytes": self.live_bytes,
            "peak_bytes": self.peak_bytes,
            "byte_ns": self.byte_ns,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "kernel_ns": self.kernel_ns,
            "allocations": self.allocations,
            "frees": self.frees,
            "transfers": self.transfers,
            "pages": self.pages,
            "tiles": self.tiles,
        }


class ResourceRecorder:
    """有界的统一事件记录器与分层成本聚合器。

    默认严格校验字段，但资源生命周期不一致（重复分配、释放未知身份）不会
    抛异常：事件以 ``duplicate`` / ``unmatched`` 状态记录并计入 ``anomalies``，
    以保证观测代码永远不会改变执行路径。
    """

    def __init__(
        self,
        *,
        clock=monotonic_ns,
        max_events=4096,
        max_identities=2048,
        max_transactions=4096,
        enabled=True,
    ):
        if not callable(clock):
            raise TypeError("clock must be callable")
        for value, name, minimum in (
            (max_events, "max_events", 1),
            (max_identities, "max_identities", 1),
            (max_transactions, "max_transactions", 1),
        ):
            _quantity(value, name, minimum)
        self._clock = clock
        self._lock = RLock()
        self.enabled = bool(enabled)
        self._events = deque(maxlen=max_events)
        self._max_identities = max_identities
        self._max_transactions = max_transactions
        self._seq = 0
        self._counts = dict.fromkeys(KINDS, 0)
        self._anomalies = 0
        self._recent_anomalies = deque(maxlen=16)
        self._tiers = {tier: TierSnapshot() for tier in TIERS}
        self._open = {}
        self._tenants = OrderedDict()
        self._sessions = OrderedDict()
        self._transactions = OrderedDict()
        self._resources = OrderedDict()
        self._dropped_transactions = 0
        self._dropped_identities = 0

    # -- 事件入口 --------------------------------------------------------
    def allocation(
        self,
        tier,
        resource,
        identity,
        nbytes,
        *,
        tenant=None,
        session=None,
        transaction=None,
        physical=True,
        detail=(),
    ):
        """记录一次分配；``physical=False`` 表示逻辑占用，不计入层级字节。"""
        if tier not in TIERS:
            raise ValueError(f"invalid tier {tier!r}")
        if resource not in RESOURCE_KINDS:
            raise ValueError(f"invalid resource {resource!r}")
        if identity is None:
            raise ValueError("allocation requires an identity")
        identity = str(identity)
        _quantity(nbytes, "nbytes", 1)
        if type(physical) is not bool:
            raise ValueError("physical must be a boolean")
        with self._lock:
            if not self.enabled:
                return None
            key = (tier, identity)
            if key in self._open:
                return self._anomaly(
                    "duplicate-allocation",
                    "alloc",
                    tier=tier,
                    resource=resource,
                    identity=identity,
                    tenant=tenant,
                    session=session,
                    transaction=transaction,
                    nbytes=nbytes,
                )
            now = self._clock()
            self._open[key] = (now, nbytes, physical, resource, tenant, session, transaction)
            if physical:
                snapshot = self._tiers[tier]
                snapshot.allocated_bytes += nbytes
                snapshot.current_bytes += nbytes
                snapshot.peak_bytes = max(snapshot.peak_bytes, snapshot.current_bytes)
            return self._emit(
                "alloc",
                timestamp_ns=now,
                tier=tier,
                resource=resource,
                identity=identity,
                tenant=tenant,
                session=session,
                transaction=transaction,
                nbytes=nbytes,
                detail=_normalize_detail(detail) + (("physical", str(physical).lower()),),
            )

    def release(
        self,
        tier,
        identity,
        *,
        status="freed",
        nbytes=None,
        tenant=None,
        session=None,
        transaction=None,
        detail=(),
        missing_ok=True,
    ):
        """关闭一次分配并结算占用时长；未知身份默认记录异常而不抛错。"""
        if tier not in TIERS:
            raise ValueError(f"invalid tier {tier!r}")
        if identity is None:
            raise ValueError("release requires an identity")
        identity = str(identity)
        with self._lock:
            if not self.enabled:
                return None
            key = (tier, identity)
            entry = self._open.pop(key, None)
            if entry is None:
                if not missing_ok:
                    raise RuntimeError("release without a matching allocation")
                return self._anomaly(
                    "unmatched-release",
                    "free",
                    tier=tier,
                    identity=identity,
                    nbytes=0 if nbytes is None else nbytes,
                    tenant=tenant,
                    session=session,
                    transaction=transaction,
                    status=status,
                )
            started_ns, allocated, physical, resource, owner_tenant, owner_session, owner_tx = (
                entry
            )
            tenant = tenant if tenant is not None else owner_tenant
            session = session if session is not None else owner_session
            transaction = transaction if transaction is not None else owner_tx
            now = self._clock()
            duration_ns = max(0, now - started_ns)
            if nbytes is not None and nbytes != allocated:
                self._record_anomaly(
                    "release-size-mismatch", identity=identity, expected=allocated, actual=nbytes
                )
            if physical:
                snapshot = self._tiers[tier]
                snapshot.current_bytes = max(0, snapshot.current_bytes - allocated)
                snapshot.freed_bytes += allocated
                snapshot.closed_byte_ns += allocated * duration_ns
            return self._emit(
                "free",
                timestamp_ns=now,
                tier=tier,
                resource=resource,
                identity=identity,
                tenant=tenant,
                session=session,
                transaction=transaction,
                nbytes=allocated,
                duration_ns=duration_ns,
                status=status,
                detail=_normalize_detail(detail) + (("physical", str(physical).lower()),),
            )

    def shrink(
        self,
        tier,
        identity,
        nbytes,
        *,
        status="partial-release",
        tenant=None,
        session=None,
        transaction=None,
        detail=(),
        missing_ok=True,
    ):
        """部分归还：保留未归还区间，结算已归还字节的占用成本。"""
        if tier not in TIERS:
            raise ValueError(f"invalid tier {tier!r}")
        if identity is None:
            raise ValueError("shrink requires an identity")
        identity = str(identity)
        _quantity(nbytes, "nbytes", 1)
        with self._lock:
            if not self.enabled:
                return None
            key = (tier, identity)
            entry = self._open.get(key)
            if entry is None:
                if not missing_ok:
                    raise RuntimeError("shrink without a matching allocation")
                return self._anomaly(
                    "unmatched-shrink", "free", tier=tier, identity=identity, nbytes=nbytes,
                    tenant=tenant, session=session, transaction=transaction, status=status,
                )
            started_ns, allocated, physical, resource, owner_tenant, owner_session, owner_tx = (
                entry
            )
            if nbytes > allocated:
                self._record_anomaly(
                    "shrink-exceeds-allocation", identity=identity,
                    allocated=allocated, requested=nbytes,
                )
                nbytes = allocated
            tenant = tenant if tenant is not None else owner_tenant
            session = session if session is not None else owner_session
            transaction = transaction if transaction is not None else owner_tx
            now = self._clock()
            duration_ns = max(0, now - started_ns)
            remaining = allocated - nbytes
            if remaining:
                self._open[key] = (started_ns, remaining, physical, resource,
                                   owner_tenant, owner_session, owner_tx)
            else:
                self._open.pop(key, None)
            if physical:
                snapshot = self._tiers[tier]
                snapshot.current_bytes = max(0, snapshot.current_bytes - nbytes)
                snapshot.freed_bytes += nbytes
                snapshot.closed_byte_ns += nbytes * duration_ns
            return self._emit(
                "free",
                timestamp_ns=now,
                tier=tier,
                resource=resource,
                identity=identity,
                tenant=tenant,
                session=session,
                transaction=transaction,
                nbytes=nbytes,
                duration_ns=duration_ns,
                status=status,
                detail=_normalize_detail(detail) + (("physical", str(physical).lower()),),
            )

    def transfer(
        self,
        source_tier,
        target_tier,
        nbytes,
        *,
        resource=None,
        identity=None,
        tenant=None,
        session=None,
        transaction=None,
        status="completed",
        detail=(),
    ):
        """记录一次跨层搬运；方向由源/目标层级推导。"""
        if source_tier not in TIERS or target_tier not in TIERS:
            raise ValueError("transfer requires valid source and target tiers")
        if source_tier == target_tier:
            raise ValueError("transfer tiers must differ")
        _quantity(nbytes, "nbytes")
        direction = _TRANSFER_DIRECTIONS.get((source_tier, target_tier))
        if resource is not None and resource not in RESOURCE_KINDS:
            raise ValueError(f"invalid resource {resource!r}")
        with self._lock:
            if not self.enabled:
                return None
            now = self._clock()
            if nbytes:
                self._tiers[source_tier].transferred_out_bytes += nbytes
                self._tiers[target_tier].transferred_in_bytes += nbytes
            self._tiers[source_tier].transfers_out += 1
            self._tiers[target_tier].transfers_in += 1
            return self._emit(
                "transfer",
                timestamp_ns=now,
                resource=resource,
                identity=None if identity is None else str(identity),
                tenant=tenant,
                session=session,
                transaction=transaction,
                nbytes=nbytes,
                source_tier=source_tier,
                target_tier=target_tier,
                direction=direction,
                status=status,
                detail=_normalize_detail(detail),
            )

    def kernel(
        self,
        resource,
        identity,
        *,
        duration_ns,
        nbytes=0,
        tenant=None,
        session=None,
        transaction=None,
        status="completed",
        detail=(),
    ):
        """记录一次内核事件；``duration_ns`` 为调用方观测到的区间。"""
        if resource not in RESOURCE_KINDS:
            raise ValueError(f"invalid resource {resource!r}")
        _quantity(duration_ns, "duration_ns")
        _quantity(nbytes, "nbytes")
        with self._lock:
            if not self.enabled:
                return None
            return self._emit(
                "kernel",
                timestamp_ns=self._clock(),
                resource=resource,
                identity=None if identity is None else str(identity),
                tenant=tenant,
                session=session,
                transaction=transaction,
                nbytes=nbytes,
                duration_ns=duration_ns,
                status=status,
                detail=_normalize_detail(detail),
            )

    def begin_transaction(self, transaction, *, tenant=None, session=None, detail=()):
        return self._transaction_event(
            "transaction", transaction, status="begun", tenant=tenant, session=session, detail=detail
        )

    def end_transaction(self, transaction, status, *, nbytes=0, detail=()):
        """结束事务：``committed``/``unchanged`` 记为提交，其余记为中止。"""
        if status not in ("committed", "unchanged", "aborted", "failed", "unknown"):
            raise ValueError(f"invalid transaction status {status!r}")
        kind = "commit" if status in ("committed", "unchanged") else "abort"
        return self._transaction_event(
            kind, transaction, status=status, nbytes=nbytes, detail=detail
        )

    # -- 组合快捷方式 ----------------------------------------------------
    def page_alloc(self, tier, identity, nbytes, **kwargs):
        return self.allocation(tier, "page", identity, nbytes, **kwargs)

    def page_free(self, tier, identity, **kwargs):
        return self.release(tier, identity, **kwargs)

    def tile_alloc(self, identity, nbytes, **kwargs):
        return self.allocation("hbm", "tile", identity, nbytes, physical=False, **kwargs)

    def tile_free(self, identity, **kwargs):
        return self.release("hbm", identity, **kwargs)

    def transaction_event(self, kind, transaction, *, status, nbytes=0, detail=()):
        """直接记录 transaction/commit/abort 事件（用于外部已有状态机）。"""
        return self._transaction_event(kind, transaction, status=status, nbytes=nbytes, detail=detail)

    # -- 快照 ------------------------------------------------------------
    def snapshot(self, *, include_events=False):
        with self._lock:
            now = self._clock()
            tiers = {}
            for tier, state in self._tiers.items():
                live_ns = sum(
                    (now - started) * nbytes
                    for (open_tier, _), (started, nbytes, physical, _resource, *_owner)
                    in self._open.items()
                    if open_tier == tier and physical
                )
                tiers[tier] = {
                    "current_bytes": state.current_bytes,
                    "peak_bytes": state.peak_bytes,
                    "allocated_bytes": state.allocated_bytes,
                    "freed_bytes": state.freed_bytes,
                    "closed_byte_ns": state.closed_byte_ns,
                    "live_byte_ns": live_ns,
                    "occupied_byte_ns": state.closed_byte_ns + live_ns,
                    "transferred_in_bytes": state.transferred_in_bytes,
                    "transferred_out_bytes": state.transferred_out_bytes,
                    "transfers_in": state.transfers_in,
                    "transfers_out": state.transfers_out,
                }
            totals = {
                "allocated_bytes": sum(row["allocated_bytes"] for row in tiers.values()),
                "freed_bytes": sum(row["freed_bytes"] for row in tiers.values()),
                "current_bytes": sum(row["current_bytes"] for row in tiers.values()),
                "peak_bytes": sum(row["peak_bytes"] for row in tiers.values()),
                "occupied_byte_ns": sum(row["occupied_byte_ns"] for row in tiers.values()),
                "transferred_in_bytes": sum(
                    row["transferred_in_bytes"] for row in tiers.values()
                ),
                "transferred_out_bytes": sum(
                    row["transferred_out_bytes"] for row in tiers.values()
                ),
            }
            for kind, count in self._counts.items():
                totals[f"{kind}_events"] = count
            snapshot = {
                "schema_version": SCHEMA_VERSION,
                "enabled": self.enabled,
                "clock": getattr(self._clock, "__name__", "custom"),
                "sequence": self._seq,
                "event_count": len(self._events),
                "anomalies": self._anomalies,
                "recent_anomalies": list(self._recent_anomalies),
                "dropped_transactions": self._dropped_transactions,
                "dropped_identities": self._dropped_identities,
                "tiers": tiers,
                "totals": totals,
                "tenants": {key: cost.to_dict() for key, cost in self._tenants.items()},
                "sessions": {key: cost.to_dict() for key, cost in self._sessions.items()},
                "transactions": {key: cost.to_dict() for key, cost in self._transactions.items()},
                "resources": {f"{resource}:{identity}": cost.to_dict()
                              for (resource, identity), cost in self._resources.items()},
                "open_allocations": [
                    {
                        "tier": tier,
                        "identity": identity,
                        "nbytes": nbytes,
                        "elapsed_ns": max(0, now - started),
                        "physical": physical,
                    }
                    for (tier, identity), (started, nbytes, physical, _resource, *_owner)
                    in self._open.items()
                ],
            }
            if include_events:
                snapshot["events"] = [event.to_dict() for event in self._events]
            return snapshot

    def recent_events(self, limit=None):
        with self._lock:
            events = list(self._events)
        if limit is not None:
            if type(limit) is not int or limit < 0:
                raise ValueError("limit must be a non-negative integer")
            events = events[-limit:] if limit else []
        return [event.to_dict() for event in events]

    def events(self):
        with self._lock:
            return tuple(self._events)

    # -- 内部实现 --------------------------------------------------------
    def _emit(self, kind, *, timestamp_ns, resource=None, **fields):
        detail = fields.pop("detail", ())
        event = ResourceEvent(
            seq=self._seq,
            kind=kind,
            timestamp_ns=timestamp_ns,
            resource=resource,
            detail=_normalize_detail(detail),
            **fields,
        )
        self._seq += 1
        self._counts[kind] += 1
        self._events.append(event)
        self._apply(event)
        return event

    def _transaction_event(self, kind, transaction, *, status, nbytes=0, tenant=None,
                           session=None, detail=()):
        if not isinstance(transaction, str) or not transaction:
            raise ValueError("transaction identity must be a nonempty string")
        _quantity(nbytes, "nbytes")
        with self._lock:
            if not self.enabled:
                return None
            return self._emit(
                kind,
                timestamp_ns=self._clock(),
                transaction=transaction,
                tenant=tenant,
                session=session,
                nbytes=nbytes,
                status=status,
                detail=detail,
            )

    def _apply(self, event):
        if event.status in ("duplicate", "unmatched"):
            return
        now = event.timestamp_ns
        for cost in self._costs_for_event(event):
            if event.kind == "alloc":
                cost.allocated_bytes += event.nbytes
                cost.live_bytes += event.nbytes
                cost.peak_bytes = max(cost.peak_bytes, cost.live_bytes)
                cost.allocations += 1
                if event.resource == "page":
                    cost.pages += 1
                elif event.resource == "tile":
                    cost.tiles += 1
            elif event.kind == "free":
                cost.freed_bytes += event.nbytes
                cost.live_bytes = max(0, cost.live_bytes - event.nbytes)
                cost.byte_ns += event.nbytes * event.duration_ns
                cost.frees += 1
            elif event.kind == "transfer":
                cost.transfers += 1
                if event.direction == "h2d":
                    cost.h2d_bytes += event.nbytes
                elif event.direction == "d2h":
                    cost.d2h_bytes += event.nbytes
            elif event.kind == "kernel":
                cost.kernel_ns += event.duration_ns
            elif event.kind in ("transaction", "commit", "abort"):
                if cost.transaction == event.transaction:
                    cost.status = event.status
                    if event.kind in ("commit", "abort"):
                        cost.ended_ns = now
        self._apply_identity(event)

    def _apply_identity(self, event):
        identity = event.identity
        if identity is None:
            return
        resource = event.resource or "unknown"
        key = (resource, identity)
        cost = self._resources.get(key)
        if cost is None:
            if len(self._resources) >= self._max_identities:
                self._dropped_identities += 1
                return
            cost = _Cost(tenant=event.tenant, session=event.session,
                         transaction=event.transaction, started_ns=event.timestamp_ns)
            self._resources[key] = cost
        cost.tenant = cost.tenant or event.tenant
        cost.session = cost.session or event.session
        cost.transaction = cost.transaction or event.transaction
        if event.kind == "alloc":
            cost.allocated_bytes += event.nbytes
            cost.live_bytes += event.nbytes
            cost.peak_bytes = max(cost.peak_bytes, cost.live_bytes)
            cost.allocations += 1
            if event.resource == "page":
                cost.pages += 1
            elif event.resource == "tile":
                cost.tiles += 1
        elif event.kind == "free":
            cost.freed_bytes += event.nbytes
            cost.live_bytes = max(0, cost.live_bytes - event.nbytes)
            cost.byte_ns += event.nbytes * event.duration_ns
            cost.frees += 1
        elif event.kind == "transfer":
            cost.transfers += 1
            if event.direction == "h2d":
                cost.h2d_bytes += event.nbytes
            elif event.direction == "d2h":
                cost.d2h_bytes += event.nbytes
        elif event.kind == "kernel":
            cost.kernel_ns += event.duration_ns

    def _costs_for_event(self, event):
        costs = []
        if event.transaction is not None:
            record = self._transactions.get(event.transaction)
            if record is None:
                record = self._transaction_cost(event.transaction)
                record.started_ns = event.timestamp_ns
            record.tenant = record.tenant or event.tenant
            record.session = record.session or event.session
            costs.append(record)
        if event.tenant is not None:
            record = self._tenants.get(event.tenant)
            if record is None:
                if len(self._tenants) >= self._max_transactions:
                    self._tenants.popitem(last=False)
                record = self._tenants[event.tenant] = _Cost(tenant=event.tenant)
                record.started_ns = event.timestamp_ns
            costs.append(record)
        if event.session is not None:
            record = self._sessions.get(event.session)
            if record is None:
                if len(self._sessions) >= self._max_transactions:
                    self._sessions.popitem(last=False)
                record = self._sessions[event.session] = _Cost(session=event.session)
                record.started_ns = event.timestamp_ns
            costs.append(record)
        return costs

    def _transaction_cost(self, transaction):
        if len(self._transactions) >= self._max_transactions:
            self._transactions.popitem(last=False)
            self._dropped_transactions += 1
        record = _Cost(transaction=transaction)
        self._transactions[transaction] = record
        return record

    def _anomaly(self, reason, kind, *, tier, resource=None, identity=None, tenant=None,
                 session=None, transaction=None, nbytes=0, status=None):
        detail = (("reason", reason),)
        if status is not None:
            detail += (("observed_status", status),)
        event = self._emit(
            kind,
            timestamp_ns=self._clock(),
            tier=tier,
            resource=resource,
            identity=identity,
            tenant=tenant,
            session=session,
            transaction=transaction,
            nbytes=nbytes,
            status="duplicate" if reason == "duplicate-allocation" else "unmatched",
            detail=detail,
        )
        self._record_anomaly(reason, identity=identity)
        return event

    def _record_anomaly(self, reason, **fields):
        self._anomalies += 1
        self._recent_anomalies.append({"reason": reason, **{k: str(v) for k, v in fields.items()}})
