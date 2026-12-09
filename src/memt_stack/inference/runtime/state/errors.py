"""State IO failures cross the control channel without losing resource ownership."""

from memt_stack.inference.protocol import SessionError


def raise_storage_error(action, error):
    if not isinstance(error, Exception) or isinstance(
        error, (SessionError, ValueError, OSError)
    ):
        raise error
    raise SessionError(f"{action}: {error}") from error
