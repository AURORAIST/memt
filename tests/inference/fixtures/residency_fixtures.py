"""Completion events used to exercise admission without timing assumptions."""


class ControlledCompletion:
    def __init__(self, *, ready=False, query_error=False, wait_error=False):
        self.ready = ready
        self.query_error = query_error
        self.wait_error = wait_error

    def query(self):
        if self.query_error:
            raise RuntimeError("Completion is unconfirmed")
        return self.ready

    def synchronize(self):
        if self.wait_error:
            raise RuntimeError("Completion wait failed")
        self.ready = True
