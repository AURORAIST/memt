# U4.3：统一账本 COT（受控实验路径）

在现有 protected window 之外，每个 Grant 最多预留一个独立、完整 Page 输出 extent。
先保证必需窗口，再尝试 optional candidate claim，不驱逐其他数据，不强制借用；容量或权益不足仍用冷窗口。
提交之前，候选仍属于写事务；实际 kernel、D2H、staging receipt 和 fence 走现有路径。
保留候选时 DevicePool move 使旧 producer handle 失效，管理器接手实际 allocation ID/generation，
账本仍保留同一个 candidate claim。Grant 结算仅解除绑定；未保留输出确认物理释放后才退还。
GMMR CAS 发布对应矩阵 manifest 后，现有 checksum / revision / shape / dtype / layout 验证成功才采用；
PhysicalLedger 原地把 candidate owner 改成正式 PageVersion owner（同一租户同一 worker，同一 ticket），不重复收费。
GMMR 私有目标 slot 的内部 CAS 不等于 SessionService 对外发布；会话事务 abort 后其 slot 被删除并 GC。
回滚、失效或可回收候选释放实际 extent 后退还；未知执行仍隔离而不假装退还。

启用 Worker 参数 coordinated_cot=True，要求 coordinated_resident_query=True。
默认关闭、尚未接入正式服务参数。每 Grant 最多一个可保留 Page 是保守第一版，不保证所有输出都命中，
并不改变 SSD/Host 写回或事务正确性；压力下退回既有 cold path。测试覆盖 CPU/CUDA
同一 allocation/claim 跨 CAS 迁移、发布前不可见、回滚释放与热读无需再上传。实际 CI 结果待确认。
