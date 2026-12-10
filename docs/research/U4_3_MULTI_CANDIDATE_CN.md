# U4.3 扩展：多候选页 COT

一个 native-update Grant 可绑定多个候选输出 extent。先预留冷执行窗口和可选双槽
staging，再按已验证的坐标集合确定性尝试候选分配，每页独立持有实际 allocation /
generation / tenant claim。可选分配不驱逐已有页面。权益或显存不足则该页走冷输出。
候选预留不超过 ledger claim cap，并保留四个 claim 位置用于后续双槽窗口和 staging。
这是元数据保守限制，不保证下一次请求一定可分配字节空间。

每个窗口只从本 Grant 的坐标授权表取 optional output，不自行分配。写回成功时
由现有 receipt 校验和 move 机制交给事务候选表；Grant fence 后未交接的输出逐个
确认退休，已交接者仍记账，CAS 发布时逐页转为正式驻留 claim。回滚仍按事务清理。
清理失败的 claim 隔离，其他可确认清理的输出继续清理。不将部分 COT 保留等同于
部分事务发布。新增真实 allocator CPU/CUDA 参数化测试，一页/两页、全量/部分/零保留、
提交/回滚及同 allocation identity adoption。运行验收尚待 CI。

## 跨事务双槽仍有独立边界

StateCoordinator 当前明确只有一个 _grant、一个 _selected、一个 ServiceLedger，
单次 NativeWindowAuthority 绑定一个 transaction_id 和 snapshot。不能把两个事务
拼成同一个 owner 或共享 CompletionReservation，否则归因及故障回滚不正确。
下一阶段应采用有界的独立 grant contexts（最多两个），每个持有自己的事件表、
claims、scope、snapshot 和成本上限；物理账本保持唯一，启动前联合检查容量与授权。
只有 fence 后才能分别结算，单个事务失败不得发布另一事务的部分结果；
无法定位故障归属时两者隔离并冻结。先实现多 Grant 状态机及真实 allocator 故障
测试，再把跨事务的 Head 执行变为可挂起/恢复的双槽任务。此处只记录边界，
尚未实现多 Grant 或跨事务重叠，不声称已有该功能。
