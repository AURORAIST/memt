"""FastAPI 应用装配：只读指标接口与可选透明代理。"""

from __future__ import annotations

import json
import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

HERE = os.path.dirname(os.path.abspath(__file__))

_HOP_BY_HOP = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "upgrade",
}
_RESPONSE_SKIP = {"connection", "keep-alive", "transfer-encoding", "content-length"}


def request_info(body, headers):
    """从请求体与请求头提取会话、租户和请求 id。"""
    session = None
    tenant = None
    request_id = None
    if body:
        try:
            payload = json.loads(body.decode("utf-8", "replace"))
            if isinstance(payload, dict):
                session = payload.get("session") or payload.get("session_id")
                metadata = payload.get("metadata")
                tenant = payload.get("tenant") or payload.get("tenant_id")
                if not tenant and isinstance(metadata, dict):
                    tenant = metadata.get("tenant")
                request_id = payload.get("request_id") or payload.get("rid")
        except ValueError:
            pass
    session = session or headers.get("x-memt-session")
    tenant = tenant or headers.get("x-memt-tenant") or headers.get("x-tenant-id")
    if not request_id:
        request_id = headers.get("x-request-id")
    return {"session": session, "tenant": tenant, "request_id": request_id}


def create_app(*, upstream, store, enable_proxy=False, proxy_timeout=600.0):
    """构造看板应用；采集器与代理配置由调用方注入，便于测试。"""
    app = FastAPI(title="MemT Dashboard", version="1.0")
    app.state.store = store
    app.state.upstream = upstream
    app.state.enable_proxy = enable_proxy
    app.state.proxy_timeout = proxy_timeout

    @app.get("/", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    def index():
        return FileResponse(
            os.path.join(HERE, "index.html"),
            media_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/summary")
    def api_summary():
        snapshot = store.snapshot()
        if snapshot["summary"] is None:
            return JSONResponse(
                {"ok": False, "error": "collector warming up"}, status_code=503
            )
        return snapshot["summary"]

    @app.get("/api/series")
    def api_series(limit: int = 600):
        return {"series": store.snapshot()["series"][-limit:]}

    @app.get("/api/events")
    def api_events(since: int = 0, limit: int = 2000):
        events = [
            dict(event)
            for event in store.snapshot()["events"]
            if event.get("seq", 0) > since
        ][-limit:]
        now = time.time()
        for event in events:
            started = event.get("received") or now
            end = event.get("finished") or now
            event["age"] = round(end - started, 3)
        return {"events": events, "now": now}

    @app.get("/api/sessions")
    def api_sessions():
        return {"sessions": store.snapshot()["sessions"]}

    @app.api_route(
        "/api/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
    def api_unknown(path: str):
        return JSONResponse({"error": "unknown api"}, status_code=404)

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    )
    async def proxy(path: str, request: Request):
        if not app.state.enable_proxy:
            return JSONResponse(
                {"error": "proxy disabled; start with --proxy"}, status_code=404
            )
        body = await request.body()
        target = request.url.path
        if request.url.query:
            target += "?" + request.url.query
        info = request_info(body, request.headers)
        event = {
            "method": request.method,
            "path": request.url.path,
            "session": info["session"],
            "tenant": info["tenant"],
            "request_id": info["request_id"],
            "received": time.time(),
            "upstream_sent": None,
            "first_byte": None,
            "finished": None,
            "status": None,
            "bytes": 0,
            "error": None,
        }
        store.add_event(event)

        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in _HOP_BY_HOP
        }
        if body:
            headers["Content-Length"] = str(len(body))

        conn = app.state.upstream._conn(
            timeout=max(app.state.proxy_timeout, 1.0)
        )
        try:
            conn.request(request.method, target, body=body or None, headers=headers)
            event["upstream_sent"] = time.time()
            response = conn.getresponse()
            event["status"] = response.status
        except Exception as exc:  # noqa: BLE001 - 上游失败按请求记录
            conn.close()
            event["error"] = str(exc)
            event["finished"] = time.time()
            store.finish_event(event)
            return JSONResponse(
                {"error": f"upstream failed: {exc}"}, status_code=502
            )

        response_headers = {
            key: value
            for key, value in response.getheaders()
            if key.lower() not in _RESPONSE_SKIP
        }

        def stream():
            try:
                while True:
                    chunk = response.read1(8192)
                    if not chunk:
                        break
                    if event["first_byte"] is None:
                        event["first_byte"] = time.time()
                    event["bytes"] += len(chunk)
                    yield chunk
            except (BrokenPipeError, ConnectionResetError) as exc:
                event["error"] = f"client disconnected: {exc}"
            except Exception as exc:  # noqa: BLE001 - 上游在读过程中断开
                event["error"] = str(exc)
            finally:
                conn.close()
                event["finished"] = time.time()
                store.finish_event(event)

        return StreamingResponse(
            stream(), status_code=response.status, headers=response_headers
        )

    return app
