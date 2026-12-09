"""Persistent byte-radix page table; updates copy only changed index paths.

A length-prefixed matrix identity and three unsigned coordinates form an exact
route without hashing or collision buckets. Node fanout is at most 256 plus a
terminal leaf. Clones retain one root; unchanged subtrees retain their identity.
"""

from dataclasses import dataclass, field
from types import MappingProxyType


def metadata_budget_bytes(page_capacity):
    """Conservative CPU allowance for bounded indices, records and diagnostics.

    One exact route has at most 154 nodes, including a 128-byte matrix name.
    Include node/edge/reference maps and retained candidate paths, plus bounded
    ledger/event history and the fixed 256KiB resolution cache within the base
    allowance. This is a reservation, not measured tensor payload.
    """
    return (16 << 20) + page_capacity * (128 << 10)


@dataclass(frozen=True, eq=False, slots=True)
class Node:
    children: object = field(default_factory=lambda: MappingProxyType({}))


def _route(key):
    name = key.matrix_id.encode("utf-8")
    coordinates = (key.layout_epoch, key.row, key.column)
    if not 1 <= len(name) <= 128 or any(
        type(x) is not int or not 0 <= x < 2**63 for x in coordinates
    ):
        raise ValueError("Invalid tile identity")
    return (
        bytes((len(name),)) + name + b"".join(x.to_bytes(8, "big") for x in coordinates)
    )


def _updated(node, changes):
    children = dict(node.children) if node is not None else {}
    grouped = {}
    for path, leaf in changes:
        if not path:
            if leaf[1] is None:
                children.pop(-1, None)
            else:
                children[-1] = leaf
        else:
            grouped.setdefault(path[0], []).append((path[1:], leaf))
    for index, edits in grouped.items():
        replacement = _updated(children.get(index), edits)
        if replacement is None:
            children.pop(index, None)
        else:
            children[index] = replacement
    return Node(MappingProxyType(children)) if children else None


@dataclass(frozen=True)
class PageTable:
    root: Node = field(default_factory=Node)

    def get(self, key):
        node = self.root
        for index in _route(key):
            node = node.children.get(index)
            if node is None:
                return None
        leaf = node.children.get(-1)
        return None if leaf is None else leaf[1]

    def updated(self, changes):
        if not changes:
            return self
        replacement = _updated(
            self.root, [(_route(key), (key, ref)) for key, ref in changes.items()]
        )
        return PageTable(replacement or Node())

    def items(self):
        pending = [self.root]
        while pending:
            for value in pending.pop().children.values():
                if isinstance(value, Node):
                    pending.append(value)
                else:
                    yield value
