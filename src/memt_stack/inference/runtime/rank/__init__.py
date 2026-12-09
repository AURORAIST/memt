# 多进程一致性：注意力 TP 组内的状态、控制命令、发布与故障恢复协商。
# 本包只做跨 rank 协商，不实现状态存储。

"""Cross-rank coordination within the attention TP group that owns a session.

- ``agreement``: collective agreement over logical state identities.
- ``control``: serialize and agree on scheduler control command results.
- ``forward``: logical agreement keys and failed-writer cleanup.
- ``publish``: two-phase transactional publication.
- ``recovery``: verify the replica payload used to restore a worker group.
- ``supervisor``: new-epoch rebuild driven by the durable decision journal.

Modules are imported explicitly to keep package import order trivial.
"""
