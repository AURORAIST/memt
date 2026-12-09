# 调用项目内置的 FLA L2 归一化内核，供 Nano 和复用同一路径的 Pro 处理记忆 Q/K。

"""Normalize Q/K with the released FLA L2 kernel."""

from memt_stack.inference._vendor.fla.modules.l2norm import l2norm_fwd


def l2norm(inputs):
    output, _ = l2norm_fwd(inputs)
    return output
