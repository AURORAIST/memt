"""FastAPI 应用装配。"""

from __future__ import annotations

import os
import sqlite3
import time

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .auth import ApiKeyAuth, Principal, load_api_keys
from .errors import StateError
from .models import (
    LeaseRequest,
    SessionCreate,
    SnapshotCreate,
    StateReport,
    TransactionRequest,
    UserCreate,
)
from .service import StateService
from .store import Store

DEFAULT_DB = "memt-state.db"


def create_app(db_path=None, api_keys=None, clock=None):
    clock = clock or time.time
    db_path = db_path or os.environ.get("MEMT_STATE_DB", DEFAULT_DB)
    store = Store(db_path, clock=clock)
    service = StateService(store, clock=clock)
    auth = ApiKeyAuth(api_keys if api_keys is not None else load_api_keys())

    app = FastAPI(title="MemT State Service", version="0.1.0")

    def current_principal(request: Request) -> Principal:
        header = request.headers.get("authorization", "")
        key = None
        if header.lower().startswith("bearer "):
            key = header[7:].strip()
        else:
            key = request.headers.get("x-api-key")
        principal = auth.principal(key)
        if principal is None:
            raise HTTPException(status_code=401, detail="invalid or missing API key")
        return principal

    @app.exception_handler(StateError)
    async def _state_error(request, exc):
        return JSONResponse({"detail": exc.message}, status_code=exc.status)

    @app.exception_handler(sqlite3.IntegrityError)
    async def _integrity_error(request, exc):
        return JSONResponse({"detail": f"conflict: {exc}"}, status_code=409)

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "service": "memt-state", "version": "0.1.0"}

    @app.get("/v1/me")
    def me(principal: Principal = Depends(current_principal)):
        return {"id": principal.id, "role": principal.role}

    # -- 用户 -------------------------------------------------------------
    @app.post("/v1/users", status_code=201)
    def create_user(
        request: UserCreate, principal: Principal = Depends(current_principal)
    ):
        return service.create_user(principal, request)

    @app.get("/v1/users")
    def list_users(principal: Principal = Depends(current_principal)):
        return service.list_users(principal)

    @app.get("/v1/users/{user_id}")
    def get_user(user_id: str, principal: Principal = Depends(current_principal)):
        return service.get_user(principal, user_id)

    @app.delete("/v1/users/{user_id}")
    def delete_user(
        user_id: str,
        force: bool = Query(False),
        principal: Principal = Depends(current_principal),
    ):
        return service.delete_user(principal, user_id, force=force)

    # -- 会话 -------------------------------------------------------------
    @app.post("/v1/users/{user_id}/sessions", status_code=201)
    def create_session(
        user_id: str,
        request: SessionCreate,
        principal: Principal = Depends(current_principal),
    ):
        return service.create_session(principal, user_id, request)

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str, principal: Principal = Depends(current_principal)):
        return service.get_session(principal, session_id)

    @app.delete("/v1/sessions/{session_id}")
    def delete_session(
        session_id: str,
        force: bool = Query(False),
        principal: Principal = Depends(current_principal),
    ):
        return service.delete_session(principal, session_id, force=force)

    # -- 租约 -------------------------------------------------------------
    @app.post("/v1/sessions/{session_id}/lease")
    def lease(
        session_id: str,
        request: LeaseRequest,
        principal: Principal = Depends(current_principal),
    ):
        return service.lease(principal, session_id, request)

    # -- 事务 -------------------------------------------------------------
    @app.post("/v1/sessions/{session_id}/transactions")
    def transaction(
        session_id: str,
        request: TransactionRequest,
        principal: Principal = Depends(current_principal),
    ):
        return service.transaction(principal, session_id, request)

    # -- 快照目录 ---------------------------------------------------------
    @app.post("/v1/sessions/{session_id}/snapshots", status_code=201)
    def create_snapshot(
        session_id: str,
        request: SnapshotCreate,
        principal: Principal = Depends(current_principal),
    ):
        return service.create_snapshot(principal, session_id, request)

    @app.get("/v1/sessions/{session_id}/snapshots")
    def list_snapshots(
        session_id: str, principal: Principal = Depends(current_principal)
    ):
        return service.list_snapshots(principal, session_id)

    @app.get("/v1/sessions/{session_id}/snapshots/{snapshot_id}")
    def get_snapshot(
        session_id: str,
        snapshot_id: str,
        principal: Principal = Depends(current_principal),
    ):
        return service.get_snapshot(principal, session_id, snapshot_id)

    @app.delete("/v1/sessions/{session_id}/snapshots/{snapshot_id}")
    def delete_snapshot(
        session_id: str,
        snapshot_id: str,
        lease: str = Query(min_length=1),
        principal: Principal = Depends(current_principal),
    ):
        return service.delete_snapshot(principal, session_id, snapshot_id, lease)

    # -- Agent 上报 -------------------------------------------------------
    @app.post("/v1/sessions/{session_id}/state")
    def report_state(
        session_id: str,
        request: StateReport,
        principal: Principal = Depends(current_principal),
    ):
        return service.report_state(principal, session_id, request)

    # -- 查询与运维 -------------------------------------------------------
    @app.get("/v1/users/{user_id}/usage")
    def usage(user_id: str, principal: Principal = Depends(current_principal)):
        return service.usage(principal, user_id)

    @app.get("/v1/admin/stats")
    def stats(principal: Principal = Depends(current_principal)):
        return service.stats(principal)

    @app.get("/v1/admin/audit")
    def audit(
        limit: int = Query(100, ge=1, le=1000),
        principal: Principal = Depends(current_principal),
    ):
        return service.audit_log(principal, limit=limit)

    @app.post("/v1/admin/prune")
    def prune(principal: Principal = Depends(current_principal)):
        return service.prune(principal)

    return app
