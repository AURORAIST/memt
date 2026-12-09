# 服务端集成：HTTP 中间件、控制通道、SGLang 钩子与工作进程装配。
# 本包是最外层适配层，导入时不会加载 SGLang。

"""Server-side integration with SGLang and the tokenizer/worker boundary.

- ``service``: tokenizer-owned leases and worker-confirmed transactions.
- ``control``: correlated control messages on SGLang's typed channel.
- ``http``/``admission``/``sse``: HTTP surface and pre-scheduling validation.
- ``hooks``: allocation, scheduler and tokenizer integration points.
- ``factory``/``shutdown``: worker runtime construction and graceful drain.

Modules are imported explicitly so hook installation stays opt-in.
"""
