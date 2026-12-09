# 客户端与服务端共用的 token 前缀摘要，用于增量续传校验。

"""Token-prefix digests shared by the client and the service.

A retained session normally resends the whole acknowledged history on every
turn. The delta form sends only the new tokens plus a short proof that both
sides agree on the acknowledged prefix: its length and a digest.

The digest is a rolling BLAKE2b, so each new turn folds in only its own tokens
instead of re-hashing the conversation. ``uint32`` little-endian encoding is
exact for every tokenizer id SGLang accepts.
"""

import hashlib
from array import array

DIGEST_SIZE = 16
DIGEST_HEX_LENGTH = 2 * DIGEST_SIZE
APPEND_KEYS = frozenset(("context_len", "prefix_hash"))


class PrefixDigest:
    """Incremental digest of an ordered token prefix."""

    __slots__ = ("_state",)

    def __init__(self, tokens=()):
        self._state = hashlib.blake2b(digest_size=DIGEST_SIZE)
        self.update(tokens)

    @staticmethod
    def _encode(tokens):
        return array("I", tokens).tobytes()

    def update(self, tokens):
        if tokens:
            self._state.update(self._encode(tokens))
        return self

    def copy(self):
        clone = PrefixDigest()
        clone._state = self._state.copy()
        return clone

    def hexdigest(self):
        # ``copy`` keeps the running state reusable for the next turn.
        return self._state.copy().hexdigest()

    @classmethod
    def from_tokens(cls, tokens):
        return cls(tokens)


def digest_tokens(tokens):
    """One-shot digest of a complete prefix."""
    return PrefixDigest(tokens).hexdigest()
