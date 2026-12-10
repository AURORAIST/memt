# U4.2：统一授权的双槽异步搬运（Worker 实验版）

复用 ProtectedWindow / PinnedHostStagingPool / _ProtectedExecution，不再创建另一套 DMA 执行器。
在同一事务的一组独立 Head 内，单个 StateCoordinator Grant 可绑定两个实际 HBM window
和分别拥有权益的输入/输出 pinned staging pool。每个 staging pool 以实际 slot capacity
和当前 worker allocation identity 登记；pinned 是 Host 总权益的子集，不另加独立预算。
启动前保证完成预留与物理分配；额外窗口、metadata、pinned 权益不足时退回 depth=1。
CPU 模式也退回 depth=1（不宣称真实重叠）。未知分配或执行仍 fail closed。

每个窗口有独立提交序号和未完成事件，H2D stream、compute stream、D2H stream 由
已有核心实现连接。复用窗口前必须完成事件、写回候选、确认实际工作；结算按热输入
借用的真实字节数扣除冷 H2D。所有窗口和 staging fence/close 后才退还物理权益。
没有跨会话原子提交。第二个 kernel 故障应使事务不公开、物理窗口清理、未确认工作
的 HBM 与 pinned claims 保持隔离。

Worker 参数 coordinated_pipeline_depth=2，默认 1。暂与 coordinated_head_vabp 互斥：
U4.1e 单 Head 粒度每次只给一个 Head Grant，没有跨请求双槽；这里先验证单事务层内
多 Head 的真实流水线，再设计联合 Head 与双槽组合。既有 model projection 未纳入
state DevicePool 账本。尚未开放 SGLang 参数，不声称端到端重叠或吞吐提升。

CUDA 回归检查真实四个 allocation claims、第二个 Head 提交时两个未确认事件、
字节结算、回滚与隔离；另有 CPU / pinned 不足回退。真实 checkpoint 可加 --pipeline，
要求实际 depth=2 并与原版数值对照。该昂贵 arm 暂不强制加入积压的 GPU CI。
