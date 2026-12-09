# 运行时子包入口。导入该命名空间时无需加载 SGLang。
#
# 目录地图（依赖自下而上）：
#   state/     逻辑状态 + GPU/Host 物理表示、拷贝、迁移、快照
#   residency/ 整次前向的 GPU 驻留准入与 LRU 换入换出
#   rank/      注意力 TP 组内的跨进程一致性协商
#   session/   会话、事务、逐次前向计划与原生 KV 配对
#   execution/ 模型前向执行与 CUDA Graph 实验
#   server/    HTTP、控制通道、SGLang 钩子与工作进程装配
#
# config.py 与 features.py 是跨层共享的部署容量和实验开关。

"""Shared session runtime; importing this namespace does not load SGLang.

Layering (lower layers never import upper layers):

``state`` -> ``residency`` -> ``session`` -> ``execution`` -> ``server``,
with ``rank`` coordinating the worker processes and ``config``/``features``
providing deployment settings and opt-in switches.
"""
