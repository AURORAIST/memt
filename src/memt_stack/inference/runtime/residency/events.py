"""Record completion on the stream that executed the current model forward."""

import torch


class ImmediateCompletion:
    """CPU work is complete when its synchronous call returns."""

    def query(self):
        return True

    def synchronize(self):
        pass


def record_completion(pool):
    device = next(iter(pool.storage.values())).device
    if device.type != "cuda":
        return ImmediateCompletion()
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event
