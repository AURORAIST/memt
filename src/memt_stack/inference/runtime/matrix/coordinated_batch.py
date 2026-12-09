"""Own independent private state steps for a coordinated model forward.

A batch is NOT a group transaction. Each successful core commit changes only
an unpublished worker candidate. WorkerSessions acknowledges writes only after
all children commit; a failing forward poisons unacknowledged candidates and
leaves their published sources intact.
"""

from .coverage import covers


class CoordinatedBatch:
    def __init__(self):
        self._children = {}
        self._commit_attempted = False
        self._closed = False

    def add(self, rid, step):
        if self._commit_attempted or self._closed or rid in self._children:
            raise RuntimeError("Invalid coordinated batch child")
        self._children[rid] = step

    def child(self, rid):
        if self._commit_attempted or self._closed:
            raise RuntimeError("Coordinated batch is not executing")
        return self._children[rid]

    def commit(self, completion=None, *, fenced=False):
        if self._commit_attempted or self._closed:
            raise RuntimeError("Coordinated batch cannot replay commit")
        self._commit_attempted = True
        if completion is not None and not fenced:
            completion.synchronize()
        # Prevalidate every child before the first private candidate commit.
        for step in self._children.values():
            step._ensure_active()
            writer = step._writer
            if writer is not None and not all(covers(writer.written, region)
                                               for region in writer.plan.writes):
                raise RuntimeError("Incomplete coordinated candidate coverage")
        for step in self._children.values():
            step.commit(completion, fenced=True)

    def close(self, completion=None):
        if self._closed:
            return
        if completion is not None:
            completion.synchronize()
        errors = []
        for rid, child in tuple(self._children.items()):
            try:
                child.close()
            except BaseException as error:
                errors.append(error)
            else:
                del self._children[rid]
        if errors:
            raise BaseExceptionGroup("Coordinated batch cleanup remains owned", errors)
        self._closed = True
