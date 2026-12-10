"""Region-based COW and atomic publication; no algorithm or update opcodes."""

from memt_stack.inference.runtime.matrix.transactions.manager import TransactionManager
from memt_stack.inference.runtime.matrix.transactions.transaction import UpdateTransaction

__all__ = ["TransactionManager", "UpdateTransaction"]
