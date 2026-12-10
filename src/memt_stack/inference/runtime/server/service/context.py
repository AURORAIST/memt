# 已确认上下文的维护：滚动摘要、持久化恢复与增量前缀校验。

"""Acknowledged-prefix context helpers."""

from memt_stack.inference.protocol import PrefixDigest, SessionError
from memt_stack.inference.runtime.config import state_directory
from memt_stack.inference.runtime.session import continuation


class ContextMixin:
    def _check_epoch(self, epoch):
        if epoch is not None and epoch != self.epoch:
            raise SessionError("Engine epoch changed; create a new session")

    @staticmethod
    def _digest_of(state):
        if state.context_digest is None:
            state.context_digest = PrefixDigest(state.context_ids)
        return state.context_digest.hexdigest()

    def _set_context(self, state, tokens, *, primed):
        """Replace the acknowledged prefix and its running digest."""
        state.context_ids = list(tokens)
        state.context_digest = PrefixDigest(tokens) if tokens else None
        state.kv_primed = bool(primed) and state.retain_kv

    def _persist_context(self, session):
        """Write a victim's acknowledged prefix before its mirror is dropped."""
        state = self.sessions.get(session)
        directory = state_directory()
        if state is None or not directory or not state.context_ids:
            return
        continuation.save(directory, session, state.context_ids)

    def _restore_context(self, session, state):
        """Re-adopt a persisted prefix after a create restored this id."""
        directory = state_directory()
        if not directory:
            return False
        tokens = continuation.load(directory, session)
        if not tokens:
            return False
        # The native session was reopened, so KV (if any) starts unprimed: the
        # next query must carry or reconstruct the full prefix.
        self._set_context(state, tokens, primed=False)
        return True

    def _discard_context(self, session):
        directory = state_directory()
        if directory:
            continuation.remove(directory, session)

    def _check_append(self, state, append):
        """Validate a delta proof against the service's acknowledged prefix."""
        if (
            append["context_len"] != len(state.context_ids)
            or append["prefix_hash"] != self._digest_of(state)
        ):
            raise SessionError(
                "Continuation prefix mismatch; resend the full acknowledged history"
            )
