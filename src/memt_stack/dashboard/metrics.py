"""Prometheus 文本解析与看板指标聚合。"""

import re
import time
from collections import OrderedDict

_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?"
    r"\s+(?P<value>[^\s]+)\s*$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
_TYPE_RE = re.compile(r"^#\s*TYPE\s+(?P<name>\S+)\s+(?P<kind>\S+)")


def parse_prometheus(text):
    """解析 Prometheus 文本为 (name, labels, value) 列表，忽略注释与坏行。"""
    samples = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        labels = {}
        for key, val in _LABEL_RE.findall(match.group("labels") or ""):
            labels[key] = val
        samples.append((match.group("name"), labels, value))
    return samples


def parse_metrics(text):
    """把 Prometheus 文本转成 counters / gauges / histograms 三组结构。

    label 中除 rank 外的维度保留在 key 里，便于按租户/事件区分；
    rank 维度在聚合时丢弃（多 rank 求和）。
    """
    types = {}
    for raw in text.splitlines():
        match = _TYPE_RE.match(raw.strip())
        if match:
            types[match.group("name")] = match.group("kind")

    counters = {}
    gauges = {}
    histograms = {}

    def key_for(name, labels):
        labels = {k: v for k, v in labels.items() if k != "rank"}
        if not labels:
            return name
        body = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{body}}}"

    for name, labels, value in parse_prometheus(text):
        base = name
        for suffix in ("_bucket", "_sum", "_count"):
            if name.endswith(suffix) and base[: -len(suffix)] in types:
                base = name[: -len(suffix)]
                break
        kind = types.get(base)
        if kind == "histogram":
            entry = histograms.setdefault(base, {"buckets": {}, "count": 0, "sum": 0.0})
            if name.endswith("_bucket"):
                entry["buckets"][labels.get("le", "+Inf")] = value
            elif name.endswith("_sum"):
                entry["sum"] += value
            elif name.endswith("_count"):
                entry["count"] += value
            continue
        key = key_for(name, labels)
        if kind == "counter":
            counters[key] = counters.get(key, 0.0) + value
        else:
            gauges[key] = gauges.get(key, 0.0) + value
    return {"counters": counters, "gauges": gauges, "histograms": histograms}


# 展示用的指标分组：聚合名 -> 原始指标名。
GAUGE_VIEW = OrderedDict(
    [
        ("sessions", "memt_sessions"),
        ("states", "memt_states"),
        ("active_requests", "memt_active_requests"),
        ("open_transactions", "memt_open_transactions"),
        ("pending_transfers", "memt_pending_transfers"),
        ("retired_states", "memt_retired_states"),
        ("pinned_slots", "memt_pinned_slots"),
        ("gpu_slots_free", "memt_gpu_slots_free"),
        ("gpu_slots_total", "memt_gpu_slots_total"),
        ("gpu_pages_free", "memt_gpu_pages_free"),
        ("gpu_pages_total", "memt_gpu_pages_total"),
        ("gpu_state_allocated_bytes", "memt_gpu_state_allocated_bytes"),
        ("request_slots_free", "memt_native_request_slots_free"),
        ("request_slots_total", "memt_native_request_slots_total"),
        ("mamba_slots_free", "memt_native_mamba_slots_free"),
        ("mamba_slots_cached", "memt_native_mamba_slots_cached"),
        ("mamba_slots_total", "memt_native_mamba_slots_total"),
        ("prefix_cached_tokens", "memt_native_prefix_cached_tokens"),
        ("hicache_pending", "memt_native_hicache_pending"),
        ("hicache_host_payload_bytes", "memt_native_hicache_gdn_host_payload_bytes"),
        ("hicache_host_budget_bytes", "memt_native_hicache_gdn_host_budget_bytes"),
        ("hicache_host_reservation_bytes", "memt_native_hicache_gdn_host_reservation_bytes"),
        ("ledger_peak_bytes", "memt_ledger_peak_bytes"),
        ("hbm_byte_seconds", "memt_ledger_hbm_byte_seconds"),
        ("physical_hbm_byte_seconds", "memt_ledger_physical_hbm_byte_seconds"),
        ("worker_cuda_allocated_bytes", "memt_worker_cuda_allocated_bytes"),
        ("worker_cuda_reserved_bytes", "memt_worker_cuda_reserved_bytes"),
        ("worker_cpu_maxrss_bytes", "memt_worker_cpu_maxrss_bytes"),
    ]
)

COUNTER_VIEW = OrderedDict(
    [
        ("sessions_created", "memt_session_created_total"),
        ("sessions_closed", "memt_session_closed_total"),
        ("forward_total", "memt_forward_total"),
        ("forward_tokens", "memt_forward_tokens_total"),
        ("commit_prepared", "memt_commit_prepared_total"),
        ("abort_total", "memt_abort_total"),
        ("admission_total", "memt_admission_total"),
        ("transactions_begun", "memt_transaction_begun_total"),
        ("hicache_loads", "memt_native_hicache_gdn_loads_total"),
        ("hicache_backups", "memt_native_hicache_gdn_backups_total"),
    ]
)


def sum_keys(source, prefix):
    """把带 label 的 key（如 memt_forward_total{commits=1}）按前缀求和。"""
    total = 0.0
    for key, value in source.items():
        if key == prefix or key.startswith(prefix + "{"):
            total += value
    return total


def build_summary(metrics, loads, capabilities, upstream, ok, latency_ms, error=None):
    gauges = metrics.get("gauges", {})
    counters = metrics.get("counters", {})
    histograms = metrics.get("histograms", {})

    gauge_view = {}
    for label, name in GAUGE_VIEW.items():
        gauge_view[label] = gauges.get(name, 0.0)
    counter_view = {}
    for label, name in COUNTER_VIEW.items():
        counter_view[label] = sum_keys(counters, name)

    lifecycle = {}
    for key, value in counters.items():
        if key.startswith("memt_http_lifecycle_events_total{"):
            body = key[key.index("{") + 1 : -1]
            event = None
            for part in body.split(","):
                if part.startswith("event="):
                    event = part.split("=", 1)[1]
            if event:
                lifecycle[event] = lifecycle.get(event, 0.0) + value

    fair = None
    for key, value in gauges.items():
        if key.startswith("memt_fair_"):
            fair = fair or {}
            fair[key.split("{")[0].replace("memt_fair_", "")] = value

    return {
        "time": time.time(),
        "upstream": {
            "url": upstream,
            "ok": ok,
            "latency_ms": round(latency_ms, 2),
            "error": error,
        },
        "capabilities": capabilities or {},
        "loads": loads or {},
        "gauges": gauge_view,
        "gauges_raw": gauges,
        "counters": counter_view,
        "counters_raw": counters,
        "histograms": histograms,
        "lifecycle": lifecycle,
        "fair": fair,
    }
