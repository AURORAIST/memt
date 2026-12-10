# 在 tokenizer 进程拦截控制回执，只关联带 MemT 前缀的消息。

"""Tokenizer-side control channel installation."""

from memt_stack.inference.runtime.server.control import PREFIX, ControlChannel


def install_tokenizer_control(manager):
    """0.5.16 instance dispatcher interception; correlate only our tagged replies."""
    from sglang.srt.managers.io_struct import GetInternalStateReqOutput

    if hasattr(manager, "memt_control"):
        return
    channel = manager.memt_control = ControlChannel(manager)
    original = manager._result_dispatcher

    def dispatch(message):
        if isinstance(message, GetInternalStateReqOutput) and (
            message.rid or ""
        ).startswith(PREFIX):
            return channel.receive(message)
        return original(message)

    manager._result_dispatcher = dispatch
