# U3.5 / U3.6 最小联合执行基线

U3.5：CI 启动真实 coordinated SGLang 服务（64 MiB state HBM，512 MiB Host，4 GiB SSD），使用三个会话和两个租户，验证并发请求、真实 ready queue 竞争、两租户 Grant 结算、撤销私有更新及所有会话关闭后的实际资源回收。旧 resident smoke 继续保留。HTTP latency 包含准入、排队、模型运行和退休确认，不是纯 GPU service time。

U3.6：MemoryRuntime 的 coordinated_batch=True 显式启用多样本前向。每个样本持有独立 GMMRMemoryStep / Snapshot / NativeDispatch / Completion Envelope，层内串行共享同一物理窗口。独立 token span 回填，不创建额外 DevicePool。所有候选预检查、私有提交完成后才确认 worker 写回执。失败时不公开任何候选，已提交的私有候选仍可被 abort 回收；不提供跨会话原子 publish。

服务默认仍保持 max_running_requests=1；可显式指定 --coordinated-max-running-requests 2 --max-running-requests 2，若需要双 Commit 则设置 --max-inflight-commits-per-rank 2。SGLang ready selector 每轮最多从每个租户选择一个 FIFO 队首，按实际 token admission 结果计数；同批次各样本串行复用一个真实 HBM window。联合模式的真实 HTTP 回归作为独立 GPU CI 门槛，实际批处理指标必须非零。层内按样本轮转不是完整的跨请求成本/驻留感知 Head 调度；跨样本资源阻塞后独立重试及取消隔离属于后续工作。未验证结果不得标记为 PASS。
