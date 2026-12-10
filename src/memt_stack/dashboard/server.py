#!/usr/bin/env python3
"""MemT 观测看板进程入口。

两种能力：
1. 指标模式：后台线程轮询上游 MemT/SGLang 的只读接口，聚合成 JSON 供页面展示。
2. 代理模式：可选地把 /v1/*、/generate、/memt/* 请求透明转发给上游，并在代理层
   记录每个请求的 received / upstream_sent / first_byte / finished 时间点，
   从而在不修改核心代码、不依赖核心打点的情况下得到逐请求时间线。

除 FastAPI/uvicorn 外不引入额外依赖。所有对上游的访问都是只读轮询或透明转发。
"""

import argparse
import os
import threading

import uvicorn

from .app import create_app
from .metrics import build_summary, parse_metrics, parse_prometheus
from .poller import poller
from .store import Store
from .upstream import Upstream

__all__ = [
    "Store",
    "Upstream",
    "build_summary",
    "create_app",
    "main",
    "parse_metrics",
    "parse_prometheus",
    "poller",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description="MemT 独立观测看板")
    parser.add_argument("--upstream", default=os.environ.get("MEMT_UPSTREAM", "http://127.0.0.1:30362"))
    parser.add_argument("--listen", default=os.environ.get("MEMT_DASHBOARD_LISTEN", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MEMT_DASHBOARD_PORT", "8099")))
    parser.add_argument("--interval", type=float, default=1.0, help="采集间隔（秒）")
    parser.add_argument("--window", type=int, default=1800, help="曲线保留点数")
    parser.add_argument("--proxy", action="store_true", help="开启透明代理以记录逐请求时间线")
    parser.add_argument("--proxy-timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    upstream = Upstream(args.upstream)
    store = Store(window_seconds=args.window)
    thread = threading.Thread(target=poller, args=(store, upstream, args.interval), daemon=True)
    thread.start()

    app = create_app(
        upstream=upstream,
        store=store,
        enable_proxy=args.proxy,
        proxy_timeout=args.proxy_timeout,
    )
    print(
        f"MemT dashboard on http://{args.listen}:{args.port}  upstream={args.upstream}  "
        f"proxy={'on' if args.proxy else 'off'}"
    )
    uvicorn.run(app, host=args.listen, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
