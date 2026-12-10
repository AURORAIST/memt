# 事务与上下文动作：开始/发布/中止事务、状态、重置、关闭与记忆读取开关。

"""Transaction and context-mutating handlers."""

import logging

from memt_stack.inference.protocol import SessionError, validate_boolean
from memt_stack.inference.runtime.config import MAX_CONTROL_ARGUMENT_LENGTH
from memt_stack.inference.runtime.state_agent import AgentError, ControlPlaneUnavailable

logger = logging.getLogger(__name__)


class TransactionMixin:
    @staticmethod
    def _string_arguments(**arguments):
        if any(
            not isinstance(value, str)
            or not value
            or len(value) > MAX_CONTROL_ARGUMENT_LENGTH
            for value in arguments.values()
        ):
            raise ValueError("Control arguments must be nonempty bounded strings")
        return arguments

    @staticmethod
    def _clear_context(state):
        # Even a lost acknowledgement may follow native KV invalidation.
        state.context_ids.clear()
        state.context_digest = None
        state.kv_primed = False
        state.last_query = None
        state.cancelled_query = None

    async def _reset_native_context(self, state, operation):
        """Clear acknowledged context only after the worker confirms the reset.

        A correlated SessionError/ValueError means the worker rejected the
        action before touching native KV, so the acknowledged prefix stays
        valid. A transport failure may follow a real KV reset, so it is treated
        as uncertain and the next turn must replay from an empty context.
        """
        try:
            result = await operation()
        except (ValueError, SessionError):
            raise
        except BaseException:
            self._clear_context(state)
            raise
        self._clear_context(state)
        return result

    async def _begin(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if self.state_control is not None:
            self._require_control_lease(session, state)
            try:
                self.state_control.transaction(
                    session,
                    "begin",
                    state.control_lease,
                    transaction_id=arguments["transaction"],
                )
            except ControlPlaneUnavailable as error:
                raise SessionError(
                    "State control plane is unavailable; writes are disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                raise SessionError(
                    f"State control plane rejected transaction: {error}"
                ) from error
        try:
            return await self._call(state, "begin", session, **arguments)
        except (SessionError, ValueError):
            self._abort_control_transaction(session, state, arguments["transaction"])
            raise

    async def _publish(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if "memory_read" in payload:
            arguments["memory_read"] = validate_boolean(
                payload["memory_read"], "memory_read"
            )
        if self.state_control is not None:
            self._require_control_lease(session, state)
            try:
                # The catalog version gates local publication: a rejected CAS
                # must leave the Candidate unpublished.
                self.state_control.transaction(
                    session,
                    "publish",
                    state.control_lease,
                    transaction_id=arguments["transaction"],
                )
            except ControlPlaneUnavailable as error:
                # Leave the Candidate open: the client may retry after recovery.
                raise SessionError(
                    "State control plane is unavailable; publication is disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                try:
                    await self._call(
                        state, "abort", session, transaction=arguments["transaction"]
                    )
                except Exception as cleanup:
                    logger.warning(
                        "Local abort after catalog rejection failed for %s: %s",
                        session,
                        cleanup,
                    )
                raise SessionError(
                    f"State control plane rejected publication: {error}"
                ) from error
        result = await self._reset_native_context(
            state,
            lambda: self._call(state, "publish", session, **arguments),
        )
        if "memory_read" in arguments:
            state.memory_read = arguments["memory_read"]
        await self._report_state(session, state)
        return result

    async def _abort(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        result = await self._call(state, "abort", session, **arguments)
        self._abort_control_transaction(session, state, arguments["transaction"])
        return result

    async def _status(self, session, state):
        return await self._call(state, "status", session)

    async def _reset(self, session, state):
        result = await self._reset_native_context(
            state, lambda: self._call(state, "reset", session)
        )
        self._discard_context(session)
        return result

    async def _close(self, session, state):
        result = await self._call(state, "close", session)
        del self.sessions[session]
        self._discard_context(session)
        self._delete_control_session(session)
        state.control_lease = None
        return result

    async def _kv_reset(self, session, state):
        return await self._reset_native_context(
            state, lambda: self._call(state, "kv_reset", session)
        )

    async def _memory_read(self, payload, session, state):
        enabled = validate_boolean(payload.get("enabled"), "enabled")
        result = await self._reset_native_context(
            state,
            lambda: self._call(state, "memory_read", session, enabled=enabled),
        )
        state.memory_read = enabled
        return result
