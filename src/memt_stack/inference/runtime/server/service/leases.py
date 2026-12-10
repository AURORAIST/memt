# 本地租约与控制面租约的获取、续期、释放与恢复。

"""Session lease lifecycle handling."""

import logging
from uuid import uuid4

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state_agent import AgentError, ControlPlaneUnavailable

logger = logging.getLogger(__name__)


class LeaseMixin:
    async def _acquire(self, session, state, ttl):
        if state.busy or (state.token and self.clock() < state.expires):
            raise SessionError("Session lease is held by another operation")
        control_token = None
        if self.state_control is not None:
            try:
                control_token = self._acquire_control_lease(session, ttl)
            except ControlPlaneUnavailable as error:
                # Already admitted sessions keep working on the local lease.
                state.control_degraded = True
                logger.warning(
                    "State control plane unavailable; serving local lease for %s: %s",
                    session,
                    error,
                )
            except (AgentError, KeyError, TypeError) as error:
                raise SessionError(
                    f"State control plane rejected lease: {error}"
                ) from error
        state.busy = True
        try:
            # Expiration is reclaimed lazily, always after a worker fence.
            if state.token or state.uncertain:
                await self._recover(state, session)
            state.token = uuid4().hex
            state.expires = self.clock() + ttl
            state.control_lease = control_token
            state.control_degraded = (
                control_token is None and self.state_control is not None
            )
            return {"lease": state.token, "ttl": ttl}
        except BaseException:
            if control_token is not None and self.state_control is not None:
                try:
                    self.state_control.lease(session, "release", token=control_token)
                except AgentError as error:
                    logger.warning(
                        "State control-plane lease rollback failed for %s: %s",
                        session,
                        error,
                    )
            raise
        finally:
            state.busy = False

    async def _renew(self, session, state, ttl):
        if self.state_control is not None and state.control_lease is not None:
            try:
                self.state_control.lease(
                    session, "renew", ttl=ttl, token=state.control_lease
                )
            except AgentError as error:
                # The local lease stays authoritative for admitted work; the
                # control-plane copy expires and can be reacquired later.
                logger.warning(
                    "State control-plane lease renew failed for %s: %s", session, error
                )
        state.expires = self.clock() + ttl
        return {"ttl": ttl}

    async def _release(self, session, state):
        result = await self._recover(state, session)
        state.token = None
        self._release_control_lease(session, state)
        return result

    async def _recover_control(self, session, state, ttl):
        result = await self._recover(state, session)
        state.expires = self.clock() + ttl
        return result
