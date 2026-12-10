"""Session-to-tenant binding state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ticket import ResourceTicket


@dataclass
class TenantSession:
    session_id: str
    tenant_id: str
    last_active: float
    resident: ResourceTicket | None = None
