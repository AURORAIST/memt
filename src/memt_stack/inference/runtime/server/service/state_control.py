# 状态控制面镜像：目录会话、租约与驻留字节上报的辅助方法。

"""Catalog/control-plane mirror helpers."""

import logging

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state_agent import AgentError

logger = logging.getLogger(__name__)


class StateControlMixin:
    def _delete_control_session(self, session):
        if self.state_control is None:
            return
        try:
            self.state_control.delete_session(session, force=True)
        except AgentError as error:
            logger.warning(
                "State catalog cleanup failed for session %s: %s", session, error
            )

    def _release_control_lease(self, session, state):
        token, state.control_lease = state.control_lease, None
        if self.state_control is None or token is None:
            return
        try:
            self.state_control.lease(session, "release", token=token)
        except AgentError as error:
            logger.warning(
                "State control-plane lease release failed for session %s: %s",
                session,
                error,
            )

    def _acquire_control_lease(self, session, ttl):
        try:
            return self.state_control.lease(
                session, "acquire", ttl=ttl, holder=self.node_id
            )["token"]
        except AgentError as error:
            if error.status != 409:
                raise
            # A restarted control plane can still hold this node's orphan lease.
            # The local service is authoritative and holds no active writer here.
            return self.state_control.lease(
                session,
                "acquire",
                ttl=ttl,
                holder=self.node_id,
                force=True,
            )["token"]

    def _require_control_lease(self, session, state):
        if self.state_control is None or state.control_lease is not None:
            return
        if state.control_degraded:
            raise SessionError(
                "State control plane is unavailable; writes are disabled "
                "until it recovers"
            )
        raise SessionError("State control plane lease is required")

    def _abort_control_transaction(self, session, state, transaction):
        if (
            self.state_control is None
            or state.control_lease is None
            or transaction is None
        ):
            return
        try:
            self.state_control.transaction(
                session, "abort", state.control_lease, transaction_id=transaction
            )
        except AgentError as error:
            logger.warning(
                "State control-plane abort failed for %s/%s: %s",
                session,
                transaction,
                error,
            )

    async def _report_state(self, session, state):
        if self.state_control is None or state.control_lease is None:
            return
        try:
            # Telemetry must not mark a committed session uncertain on failure.
            observation = await self.channel().call(
                state.rank, "state", session=session, incarnation=state.incarnation
            )
            self.state_control.report_state(
                session,
                int(observation.get("resident_bytes", 0)),
                node_id=self.node_id,
                lease=state.control_lease,
            )
        except Exception as error:
            logger.warning("State report failed for session %s: %s", session, error)
