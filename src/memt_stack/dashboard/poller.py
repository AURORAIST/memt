"""后台轮询上游指标并聚合为看板摘要。"""

import time

from .metrics import build_summary, parse_metrics


def poller(store, upstream, interval):
    capabilities = None
    capabilities_at = 0.0
    while True:
        started = time.time()
        ok = True
        error = None
        metrics = {}
        loads = {}
        try:
            metrics = parse_metrics(upstream.get_text("/memt/metrics"))
        except Exception as exc:  # 上游未就绪或接口缺失时保持页面可用
            ok = False
            error = f"metrics: {exc}"
        try:
            info = upstream.get_json("/v1/loads")
            loads_list = info.get("loads") or []
            loads = loads_list[0] if loads_list else {}
        except Exception as exc:
            ok = False
            error = (error + "; " if error else "") + f"loads: {exc}"
        if time.time() - capabilities_at > 30:
            try:
                capabilities = upstream.get_json("/memt/capabilities")
                capabilities_at = time.time()
            except Exception:
                pass
        latency = (time.time() - started) * 1000
        summary = build_summary(
            metrics, loads, capabilities, upstream.base_url, ok, latency, error
        )
        series_point = {
            "t": summary["time"],
            "gauges": {
                k: summary["gauges"].get(k, 0)
                for k in (
                    "sessions",
                    "active_requests",
                    "states",
                    "mamba_slots_free",
                    "mamba_slots_cached",
                    "request_slots_free",
                    "hicache_pending",
                    "hicache_host_payload_bytes",
                    "gpu_pages_free",
                )
            },
            "counters": {
                k: summary["counters"].get(k, 0)
                for k in ("forward_total", "abort_total", "sessions_created", "sessions_closed")
            },
            "loads": {
                "num_running_reqs": loads.get("num_running_reqs"),
                "num_waiting_reqs": loads.get("num_waiting_reqs"),
                "token_usage": loads.get("token_usage"),
                "gen_throughput": loads.get("gen_throughput"),
                "cache_hit_rate": loads.get("cache_hit_rate"),
            },
        }
        store.set_summary(summary, series_point)
        time.sleep(max(0.05, interval - (time.time() - started)))
