# U4.1c：驻留读 Grant（Worker opt-in）

新增 StateCoordinator.authorize_resident，精确核对 resident claim 的租户、worker epoch、
版本身份、角色及 Grant 范围。完成确认仅解除 grant 绑定，不退休物理页。未知执行仍
隔离 claim 并冻结。同步冷页上传使用独立的 page-residency Grant，H2D/CPU copy 由
真实 buffer.write 前 submit、后 confirm；热读只结算 compute。无第二套缓存。

MemoryRuntime(coordinated_resident_query=True) 启用 Worker 实验路径。Query 通过
现有 PageResidencyManager 获取实际 pinned PageVersion 的 resident lease，计算后
fence 并结算；下次访问同版本避免重复上传。若配额/容量不足，先清空可安全驱逐的
驻留页，走原有 cold provider。所有更新在进入 protected update Grant 前清空驻留页，
因此尚未实现 update 命中复用或跨 Head 调度。此保守策略可能抵消收益，不是最终性能方案。
默认服务入口未开启实验选项；U3 原有空池检查仍适用，实验模式检查真实 allocation 总量与账本。
单元回归在 CPU/CUDA 实际 allocator 上验证连续读的 upload_bytes 不增长且 resident claim 不退休。
真实模型和完整 HTTP 验收仍需后续接入。禁止将新增测试等同已执行通过。
