"""控制面业务异常与标识校验。"""

import re

_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class StateError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def check_identifier(value, field):
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise StateError(f"invalid {field}", 400)
    return value
