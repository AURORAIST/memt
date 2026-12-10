# U6.7.4 多 Grant 并发状态机设计

状态：设计基线（尚未实现、尚未测试、不得用于并发生产执行）

## 1. 目标与非目标

U6.7.3 已把同一 arrival batch 的候选请求交给真实 `StateCoordinator.choose()`，但 Coordinator 仍只有一个全局 `_selected / _grant / _state` 和一个共享 `ServiceLedger`，所以选中一个请求后，其他请求必须等待该 Grant settle。

U6.7.4 的目标是在同一个 Runtime、DevicePool、PhysicalLedger 下允许有限数量的独立 Grant 同时处于 authorized / started / retiring 状态，并保持每个 Grant 的成本账本、资源 claim、Fence 和终态互相隔离。

本阶段先支持 **immutable resident read** 并发。Native update / COW candidate publication、多写者、跨租户写、任意窗口复用不在首个实现范围。读并发不能改变 PageVersion、物理 owner 或发布版本。

## 2. 当前单 Grant 限制（代码事实）

`StateCoordinator` 当前持有：
- 单个 `_selected`、`_grant`、`_state`、`_cancelled`；
- 一个 `ServiceLedger`，其 `open()` 在 ledger 已有 Grant 时拒绝；
- `choose()` 只允许 `_state == idle`；
- `authorize_resident()` 将 resident claim 的单值 `claim.grant` 设为当前 Grant；
- `_check()` 依赖 Grant 对象等于全局 `_grant`；
- `unknown()` 将 Coordinator 全局冻结。

已有 `GrantGroup` 不是通用并发 Grant：它是显式 opt-in、最多两个 native-update lane 的原子授权组；共享 Resident claim 被禁止，且任意 lane unknown 会把组内所有 lane quarantine。不能直接把它当成多租户并发读实现。

## 3. 核心对象模型

### 3.1 GrantRecord（新增内部记录）

每个 Grant 独立保存：
- `grant_id`、不可变 `Operation`、状态；
- `upper_credits`、`reserved_credits`、CostProfile ID；
- 独立 `ServiceLedger`（events / submitted / unknown）；
- claim bindings（resident read claims）；
- borrow lease ID（如果跨租户）；
- cancel 标志、创建/开始/结束单调时钟；
- stream/fence token 与完成证明。

Coordinator 保存：
- `_grants: dict[grant_id, GrantRecord]`；
- `_resident_readers: dict[claim_id, set[grant_id]]`；
- `_tenant_reserved_credits: dict[tenant, int]`；
- `max_inflight_grants` 硬上限；
- 每个 Grant 的终态 receipt；不再用单个 `_grant` 表示所有在途操作。

Grant ID 单调递增且不复用。操作 ID 在整个 Coordinator epoch 内唯一；拒绝重复活动 operation_id。

### 3.2 状态机

每个 Grant 独立迁移：

```text
SELECTED -> AUTHORIZED -> STARTED -> RETIRING -> SETTLED
    |            |           |
    |            |           +-> UNKNOWN（Fence/执行结果不确定）
    |            +-> SETTLED（确认未启动、无工作）
    +-> ABANDONED（未绑定资源且选择已撤销）
```

- `AUTHORIZED -> SETTLED` 只允许在确定没有任何 work submit / kernel launch 的情况下发生。
- `STARTED -> RETIRING` 必须拿到该 Grant 的独立 Fence 完成证明。
- `UNKNOWN` 不得伪造 receipt，不得释放对应物理 claim 或借用访问 Fence。
- `SETTLED` 是幂等终态；重复 settle 返回相同 receipt 或明确拒绝，不能二次扣费。
- 一个 Grant 的 cancel / finish / settle 不得更改其他 Grant 的状态或 ServiceLedger。

## 4. DRR 选择与额度预留

多 Grant 下不能简单并行调用旧 `choose()`：旧逻辑只考虑已结算 deficit，会让同一租户在多 Grant 同时在途时重复花费同一份正 deficit。

新选择器采用以下账本：

`effective_deficit[t] = deficit[t] - tenant_reserved_credits[t]`

一次 `choose_batch(eligible_operations, limit)` 在 Coordinator 锁内完成：
1. 验证候选上界、Tenant、Operation ID、资源/版本 readiness 由可信调用方提供。
2. 排除已活动、重复、超过 max_cost 的 Operation。
3. 依据 active tenant 和 quantum 进行 deficit refill。
4. 依确定性排序逐项选择 effective deficit 为正的候选。
5. 对每个选中项预留其 upper credits，更新 tenant_reserved_credits。
6. 返回独立 Selection token；尚未授权的选择也受 max_inflight_grants 限制。
7. 如果授权前 revalidate 失败，撤销 token 并释放预留；不得扣除实际服务 deficit。

settle 时：
- 从 tenant_reserved_credits 释放该 Grant 的 upper reservation；
- 用已确认实际 credits 扣减 tenant deficit；
- 实际值超过 upper 或累计工作超过 Operation.upper，按既有 fail-closed 策略冻结相应安全域；
- 绝不使用预测工作量替代确认工作量。

选择顺序需有稳定 tie-breaker（sequence、tenant、operation_id），保证同一 trace 可复现。

## 5. 物理资源与共享只读页

### 5.1 Resident read claim

目前 `PhysicalLedger Claim.grant` 是单值，不能同时代表多个只读 Grant。首版不把它改成任意多写者引用，而是新增 Coordinator 侧 `_resident_readers[claim_id]`：

- 多个只读 Grant 可以绑定同一个 active resident claim；
- claim 必须是 HBM、role=resident、generation/extent 身份匹配、无 holder 冲突、无 writer Grant；
- 每个 Grant 都要独立通过 PageVersion、owner、worker epoch、snapshot、borrow Lease、revalidate 校验；
- 新增 reader 时原子登记 Grant ID；完成后只移除自己的 ID；
- reclaim 必须检查 reader set 为空；非空时页面处于 in-flight，禁止 retire；
- 读者集合为空之前，不允许写入、替换、evict 或 generation 递增；
- 任何 unknown reader 保留在集合中并将页面 quarantine，不能清空 reader set 以“恢复”容量。

`claim.grant` 仍用于独占窗口/写入/candidate，不用于共享只读 Grant。未来写入路径必须与 resident reader set 互斥。

### 5.2 跨租户 BorrowLease

每个 borrower Grant 独立执行 `begin_access` / `end_access`：
- Lease 的 in-flight 计数必须按每个实际 Grant 增减；
- revoke 阻止新 Grant，但不能中断已有读者；
- 只有所有对应 Grant 都 Fence 完成、DeviceLease 释放后才允许 confirm_return；
- 单个 borrower Grant settle 不能提前归还仍被其他 Grant 使用的 Lease；
- Lease ID 与 claim/page generation 绑定，不能只凭租户名授权。

### 5.3 不同页与同页并发

- 不同 resident page：允许在 max_inflight 限制内并发。
- 同一 immutable resident page：允许多个只读 Grant，共享 reader set；底层 PageDeviceLease 仍逐 Grant 独立获取和 Fence。
- 同一页的更新/evict：必须等待 reader set 清空；本阶段不实现写入等待队列，只返回明确的 blocked/retry 状态。
- 同一 BorrowLease 多读：每个访问都独立计数；归还需等待计数为零。

## 6. 失败隔离与冻结域

将失败分成三类：

1. **Grant-local failure**：输入 revalidate 失败、尚未启动时取消、普通请求拒绝。只终结该 Grant、释放其预留，不触碰其他 Grant。
2. **Grant-local unknown work**：该 Grant 的 stream/event/Fence 不确定。只 quarantine 它绑定的 resident claim / Lease access / grant record；同一物理页新读被阻止。其他不相交页面上的 Grant 可以继续 Fence/settle。
3. **Coordinator/PhysicalLedger integrity failure**：claim 身份损坏、全局账本不一致、DevicePool 设备级同步失败。冻结整个 Coordinator/设备安全域。

未知工作不等于可安全忽略。即使其他 Grant 可完成，Coordinator 也不能在设备级同步失败时继续接收新工作。冻结范围必须由错误类型和底层设备同步证据决定，不得靠异常字符串推断。

## 7. 锁与异步执行约束

- Coordinator 锁只保护选择、预留、状态迁移、claim reader set 和账本变更。
- 不得在 Coordinator 锁内调用 CUDA、provider、PageResidencyManager、Lease 外部回调或等待 Fence。
- 启动和 Fence 采用两阶段协议：锁内验证并标记，锁外提交/等待，锁内核验 Grant token 后确认。
- 每个异步回调必须携带 grant_id + generation/fence token；迟到回调不能完成新 Grant。
- 锁顺序固定：Coordinator → PhysicalLedger 内部共享锁；不得从 DevicePool callback 反向获取 Coordinator 锁。
- callback 只提交事件，不执行任意用户代码。

## 8. 有界性

首版默认 `max_inflight_grants=8`（配置值，不代表最佳值），并为以下资源设硬上限：
- active + selected Grant 数；
- 每 Grant 的事件数；
- 同一 PageVersion 的 reader 数；
- 活动 operation ID 数；
- 待处理 completion 事件数。

超出上限必须 backpressure/reject，不允许无界队列或静默丢弃事件。

## 9. 实现顺序

### U6.7.4-A：纯状态机与账本
- 引入 GrantRecord、Selection token、每 Grant ServiceLedger。
- 加入多 Grant 选择、upper reservation、独立 settle。
- 先用无 GPU mock/确定性 clock 测状态迁移。
- 此子阶段不接 ResidencyAuthority，不允许真实并发读。

### U6.7.4-B：Resident read sharing
- 引入 resident reader set 和 generation-qualified binding。
- 把 `authorize_resident` / `read` 接入独立 Grant API。
- 加入同页多读、不同页多读、读期间 reclaim 拒绝、owner revoke 等集成测试。

### U6.7.4-C：异步执行和 Fence
- 为每 Grant 绑定独立 stream/event/Fence token。
- 并发执行真实 read callback；完成后逐 Grant settle。
- 注入单 Grant exception、Fence timeout、迟到 callback、同页多读者中一个失败等故障。

### U6.7.4-D：Replay 与 GPU 验收
- Replay 使用有界 worker/arrival queue；实际选择由 choose_batch 完成。
- 同 trace 比较 U6.7.3 串行与 U6.7.4 并发。
- 报告 queue wait、execution overlap、per-tenant service、Jain demand satisfaction、HBM peak、Lease return latency。
- CPU 仅验证状态机和并发正确性；GPU overlap/throughput 必须在目标 CUDA 设备上单独验收。

## 10. 验收矩阵

| 类别 | 必须覆盖 |
|---|---|
| DRR | upper reservation 防超卖；settle 按实际扣费；不同权重可复现 |
| Grant isolation | A cancel 不影响 B；A settle 不清空 B ledger；A failure 不回滚 B |
| Resident sharing | 同页 2/8 reader；reader set 正确增减；同页 evict/write 被阻止 |
| Lease | revoke 阻止新读；多个在途读都 Fence 后才可归还 |
| Failure | 单 Grant unknown quarantine 精确资源；设备级 unknown 全局冻结 |
| Races | authorize/cancel、start/cancel、finish/late callback、reclaim/read |
| Bounds | max_inflight、per-page readers、event budget 均拒绝超限 |
| Compatibility | 旧单 Grant API 行为不变；GrantGroup 既有 native-update 测试不回归 |

## 11. 明确不做的捷径

- 不用线程池包住旧 `choose()`：它仍是全局单 Grant 状态。
- 不把 `GrantGroup` 改名为多 Grant：它有不同的原子组语义和失败隔离策略。
- 不把 `claim.grant` 改成任意 list 后就宣称并发安全：还必须有 reader/writer 互斥、Lease in-flight 和 reclaim fencing。
- 不以 Python 线程重叠时间冒充 CUDA Kernel overlap。
- 不在没有 Fence 证明时释放 DeviceLease、BorrowLease 或物理 claim。

## 12. 当前状态

本文件定义 U6.7.4 的设计基线。实现尚未开始；现有 U6.7.3 仍是 deterministic simultaneous-arrival contention with serialized grants。必须先完成 A 阶段状态机和单元测试，再接入真实 resident read。


## 13. U6.7.4-A 实现记录（首个状态账本切片）

已在 `state_coordination.py` 新增 `StateCoordinator.choose_batch()` 与 `GrantBatch`：
- 每个选中 Operation 有独立 `ServiceLedger` / Grant / pending events / lane state。
- 选择时按租户 upper-credit reservation 更新 `_reserved_credits`；DRR 选择使用 `deficit - reserved_credits`，避免同一份 Deficit 被多个在途选择重复使用。
- 上限固定为 8 个 lane；每个 lane 仍受既有 max_cost、max_candidates、max_events 约束。
- `authorize()` 对所有 lane 做先验证后绑定，要求每个 lane 提供独立物理 claims，不允许共享 claim。
- 每个 lane 可独立 start / submit / confirm / finish / settle；settle 释放自己的 upper reservation，并只按 provider 确认的实际 credits 扣减 Deficit。
- 旧单 Grant API 与既有 GrantGroup API 保持独立；batch 活动期间旧 API 被状态机拒绝。

新增状态机测试覆盖：不同租户独立结算、同租户 upper reservation 防重复超用、授权原子性、事件预算、重复 settle 拒绝。

**边界：** 本阶段只实现多 lane 选择/授权/账本状态，不接入并发 provider 执行，不支持同一 resident claim 多读共享，不实现跨租户 Lease 的多访问计数。unknown work 仍按保守策略冻结 Coordinator / 相关物理账本。测试已提交，尚未取得 CI 结果。
