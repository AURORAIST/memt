# 完成事件占位：同步立即完成与延迟 GPU 事件两种查询语义。

"""Completion placeholders for matrix execution."""


class ImmediateCompletion:
    def query(self):
        return True


class DeferredCompletion:
    def __init__(self):
        self.event = None

    def set(self, event):
        if self.event is None:
            self.event = event

    def query(self):
        return self.event is not None and self.event.query()
