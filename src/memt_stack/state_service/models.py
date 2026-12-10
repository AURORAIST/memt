"""控制面请求/响应模型。"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    user_id: Optional[str] = None
    max_sessions: int = Field(default=8, ge=1)
    max_resident_bytes: int = Field(default=0, ge=0)
    max_snapshots: int = Field(default=16, ge=0)
    max_snapshot_bytes: int = Field(default=0, ge=0)


class SessionCreate(BaseModel):
    session_id: Optional[str] = None
    model_identity: str = Field(min_length=1, max_length=512)
    node_id: Optional[str] = None


class LeaseRequest(BaseModel):
    action: Literal["acquire", "renew", "release"]
    ttl: float = Field(default=30.0, gt=0, le=3600)
    token: Optional[str] = None
    holder: Optional[str] = None
    # 单个推理节点在控制面重启后可能残留旧租约；force 只用于节点确认本地无写者时。
    force: bool = False


class TransactionRequest(BaseModel):
    action: Literal["begin", "publish", "abort"]
    transaction_id: Optional[str] = None
    lease: str = Field(min_length=1)
    result_version: Optional[int] = Field(default=None, ge=0)


class SnapshotCreate(BaseModel):
    snapshot_id: Optional[str] = None
    version: Optional[int] = Field(default=None, ge=0)
    bytes: int = Field(ge=0)
    content_hash: str = Field(min_length=1, max_length=128)
    tier: str = Field(default="cold", max_length=32)
    lease: str = Field(min_length=1)
    # 快照保留期；None 表示随会话保留，由显式删除或清理接口回收。
    ttl: Optional[float] = Field(default=None, ge=0)


class StateReport(BaseModel):
    resident_bytes: int = Field(ge=0)
    node_id: Optional[str] = None
    lease: Optional[str] = None
