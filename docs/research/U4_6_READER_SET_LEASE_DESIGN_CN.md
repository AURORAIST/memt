# U4.6：共享 Resident Reader Set 与 Reader Lease 设计

状态：设计基线（待实现）
目标分支：`integration/v3.4-unified`
设计基线提交：`015cbfdc15f5196dc5401d0f97c58505e63b165c`

## 1. 问题定义

当前 `GrantGroup.authorize()` 将所有 lane 的 Claim 放入同一个 `used` 集合，并拒绝任意重叠。该规则把两种不同的资源语义混在一起：

- Window、Candidate、Output：独占写入或独占执行资源，不能跨 Grant 重叠。
- Resident Page：不可变版本的只读输入，可以被多个 Grant 同时读取。

当前 `_Claim.grant: int | None` 只能表达一个独占 Grant，不能表达多个并发读者。当前 `holders` 是外部持有者集合，不携带 Grant 生命周期、Fence 状态和 Reader 身份，不能直接充当 Grant Reader Set。

因此本设计不删除冲突检查，而是将 Claim 分为独占集合与共享只读集合，并引入独立 Reader Lease。

## 2. 设计目标与非目标

### 2.1 目标

1. 同一个 HBM Resident Claim 可被多个合法 Grant 并发只读。
2. 每个 Grant 获得唯一 Reader Lease，只能释放自己的 Lease。
3. 授权、Reader Lease 注册和 Grant 发布在同一个协调锁下原子完成。
4. 未启动取消可立即释放；已启动工作必须等待可信 Fence 确认后才能释放。
5. 未知完成保留 Lease 和物理占用，进入隔离状态，禁止误回收。
6. 一个 Grant 结束、取消或结算不得影响其他 Grant 的 Reader Lease。
7. 物理 Claim 只有在 Reader Set、外部 holders、独占 Grant 均为空时才能回收。
8. 兼容单 Grant 的 `authorize_resident` 路径，不允许只修复 Group 而留下单 Grant 生命周期漏洞。

### 2.2 非目标

- 本阶段不实现跨租户 Resident 共享。先限定同租户、同 Worker Epoch、同一不可变 Page Version。
- 不改变 GPU Kernel、DMA、Page Layout 或矩阵语义。
- 不实现自动恢复未知 CUDA Fence。未知状态必须保守隔离，恢复策略另行设计。
- 不将 Reader Lease 计为新的物理 Allocation；多个 Reader 不能重复计算同一份 HBM 容量。
- 不把服务成本、租户配额和物理字节占用混成一个账本。

## 3. 资源分类与授权规则

| Claim 类型 | 多 Grant 重叠 | Grant 绑定方式 | 回收条件 |
|---|---|---|---|
| Window | 禁止 | 独占 `claim.grant` | Fence 后退休 |
| Candidate / Output | 禁止 | 独占 `claim.grant` | 按事务所有权交接或回收 |
| Resident | 允许只读共享 | 独立 Reader Lease；不占用单值 `claim.grant` | Reader Lease 全部释放且无其他保护 |
| 其他角色 | 默认禁止 | 沿用既有显式契约 | 按角色契约 |

跨 lane 授权时分别构造：

- `exclusive_claims`：每个 lane 的 Window、Candidate、Output。
- `reader_requests`：每个 lane 对 Resident 的读取请求。

规则：

1. 任意两个 lane 的 `exclusive_claims` 不得重叠。
2. Resident 可在多个 lane 的 `reader_requests` 中重复出现。
3. Resident Claim 不得同时出现在任何 lane 的独占集合中。
4. 同一 lane 内重复 Claim 仍然拒绝。
5. Resident 必须满足 HBM、active、role=resident、provider=page-residency、tenant 相同、worker_epoch 相同、state_incarnation 与请求版本一致。
6. Resident 的版本身份必须由可信 Residency Adapter 重新验证；不能由普通请求参数自证。
7. 不允许在已有写者、待回收状态或 quarantine 状态下注册新 Reader。

## 4. Reader Lease 数据模型

建议新增不可变记录：

```python
@dataclass(frozen=True)
class ReaderLease:
    lease_id: str
    claim_id: int
    grant_id: int
    owner: Owner
    version_id: str
    state: str
```

状态：

- `AUTHORIZED`：Grant 已授权，但 GPU 工作尚未启动。
- `ACTIVE`：对应执行已启动，Reader 正在被 GPU 工作使用。
- `RELEASED`：未启动取消，或已确认 Fence 后释放。
- `UNKNOWN`：GPU 完成状态无法确认，Lease 必须保留。

`lease_id` 全局唯一且不可复用。Lease 绑定 `claim_id + grant_id + owner + version_id`，不可在运行中转移给另一个 Grant。

每个 `_Claim` 增加 `readers: dict[lease_id, ReaderLease]` 或等价的有界 Reader Set。全局 Ledger 维护 Lease 索引，以便按 Lease ID 精确查找和防止重复释放。

现有 `holders` 保留为外部物理持有关系，不再承担 Grant Reader 语义。物理回收同时检查 `holders` 与 `readers`。

## 5. PhysicalLedger 接口契约

建议提供批量原子接口，具体命名可在实现时与仓库风格统一：

### 5.1 `register_readers(requests)`

输入每项至少包括 Claim ID、Lease ID、Grant ID、Owner、Version ID。

在 Ledger 锁内先完整验证全部请求，再一次性注册。任何请求失败时，不得留下部分 Reader Lease。

必须拒绝：

- 不存在或非 active 的 Claim。
- 非 Resident、非 HBM 或已 quarantine/retiring 的 Claim。
- 版本、租户、Worker Epoch 不匹配。
- Lease ID 重复。
- Claim 已存在不兼容的独占 Grant。
- Reader 数超过配置上限。
- 同一批请求内部出现重复 Lease ID。

同一 Claim 在一个批次中可注册多个不同 Grant 的 Reader Lease。

### 5.2 `activate_reader(lease_id)`

仅允许 `AUTHORIZED -> ACTIVE`。重复启动、未知 Lease、已释放或 UNKNOWN Lease 均拒绝。

Group 的所有 lane 在统一授权后启动时，应在协调锁下完成对应 Lease 激活。若执行器不能保证所有 lane 同时启动，应按 lane 激活，并保留明确的 lane 状态。

### 5.3 `release_reader(lease_id, ...)`

只允许两种安全释放路径：

- `AUTHORIZED -> RELEASED`：确认 GPU 工作尚未启动的取消路径。
- `ACTIVE -> RELEASED`：必须提供可信 Fence 已完成的事实。

不能由调用方仅传一个不受验证的普通布尔值来伪造 Fence。实际实现应让协调器只在既有 `finish(..., fenced=True)` 的可信边界内调用内部释放方法；公开 Ledger API 不应成为绕过执行器 Fence 的入口。

重复释放、跨 Grant 释放、释放其他 Lease、ACTIVE 状态无 Fence 释放均拒绝。

### 5.4 `mark_reader_unknown(lease_id)`

将 Lease 置为 UNKNOWN，保留在 Claim Reader Set 中；对应 Claim 进入 quarantine 或等价的不可回收状态，并冻结相关 Admission。

未知状态不得通过普通 cancel、finish、settle 或重复释放清除。

### 5.5 回收规则

`request_retirement(claim)` 和 `retire(receipt)` 均必须检查：

```text
claim.state == ACTIVE / RETIRING as appropriate
claim.grant is None
claim.holders is empty
claim.readers is empty
retirement receipt matches exact owner + allocation
provider retirement is confirmed
```

只要任一 Reader Lease 为 AUTHORIZED、ACTIVE 或 UNKNOWN，均禁止回收。

## 6. GrantGroup 原子授权流程

`GrantGroup.authorize(bindings)` 保留现有“先验证全部、后修改任何状态”的两阶段结构。

### Phase A：只读验证

1. 验证 group 身份、全部 lane 状态和完整 bindings。
2. 对每个 lane 调用既有 prepared-resource 校验。
3. 将每个 lane 的 Claim 拆分为 Window、Candidate、Resident。
4. 校验独占 Claim 全局不重叠。
5. 校验 Resident 与独占 Claim 集合不交叉。
6. 校验所有 Resident 的版本和归属。
7. 校验所有 Lease ID 尚未使用、Reader 容量足够。
8. 校验没有遗漏的 prepared Window/Candidate。

### Phase B：同锁原子发布

1. 为每个 lane 分配唯一 Grant ID。
2. 为每个 Resident 读取关系分配唯一 Reader Lease ID。
3. 通过 PhysicalLedger 批量注册所有 Reader Lease。
4. 只给 Window、Candidate、Output 设置独占 `claim.grant`。
5. 打开各 lane 的 ServiceLedger。
6. 将所有 lane 状态改为 authorized。
7. 返回全部 Grant。

任何可能失败的验证必须在 Phase B 之前完成。Phase B 的批量注册必须有 all-or-nothing 保证。实现中仍需为异常路径提供显式补偿，不能依赖“通常不会抛异常”。

## 7. 生命周期与执行器边界

### 7.1 未启动取消

```text
AUTHORIZED
   |
   +-- cancel before start
           |
           v
        RELEASED
```

只有协调器能够证明 lane 尚未启动时，才允许直接释放 Reader Lease。随后该 lane 可进入既有结算流程；其他 lane 的 Lease 不受影响。

### 7.2 正常执行

```text
AUTHORIZED
    |
    | start
    v
  ACTIVE
    |
    | GPU work + Fence confirmed
    v
 RELEASED
    |
    | independent transaction settlement
    v
 SETTLED
```

Fence 确认后只释放当前 Grant 对应的 Lease。Resident Claim 仍可被其他 Grant 读取；只有最后一个 Reader Lease 释放后，才具备回收资格。

### 7.3 未知完成

```text
ACTIVE
   |
   | timeout / lost event / uncertain process exit
   v
 UNKNOWN
   |
   +-- retain Lease and physical commitment
   +-- quarantine Claim
   +-- reject retirement
   +-- reject unsafe reuse
```

当前 Native Group 执行器若不能证明 lane 间失败隔离，继续沿用 group-wide conservative unknown：所有仍在执行的 lane 进入 UNKNOWN。未来只有在独立 stream、独立 event、独立资源集合和故障传播边界均被证明后，才允许缩小到单 lane 隔离。

## 8. 单 Grant 路径兼容

Reader Lease 必须覆盖现有 `StateCoordinator.authorize_resident()`，不能只服务于 Group。

单 Grant 的 resident 授权改为：

1. 验证 immutable Resident。
2. 创建一个 Reader Lease。
3. 不将 Resident Claim 写入单值 `claim.grant`。
4. start 时激活 Lease。
5. 未启动取消时释放 AUTHORIZED Lease。
6. finish 仅在 Fence 确认后释放 ACTIVE Lease。
7. settle 检查本 Grant Lease 已 RELEASED，但允许其他 Grant 的 Reader Lease 继续存在。

对非 Resident 的 Window/Candidate 保持现有独占 Grant 逻辑。

## 9. 锁、并发和死锁规则

- 继续复用 `StateCoordinator._lock` 与 `PhysicalLedger` 共用的同一个 RLock，不引入第二把跨对象锁。
- 所有 Reader Set、Claim 状态和 Grant 状态转换必须在该锁内完成。
- 锁内不执行 Provider IO、CUDA synchronize、Fence wait、DMA 或磁盘操作。
- Fence 由执行器在锁外等待；确认后进入协调器，在锁内完成 Lease release 和状态发布。
- 不能先释放 Lease 再等待 Fence。
- 不允许通过独立的 `holders` 操作替代 Reader Lease 的状态转换。
- Reader Lease 数量、每 Claim 最大 Reader 数和全局 Reader 数必须有界。

## 10. 关键不变量

1. 一个 Grant 对同一 Claim 最多拥有一个 Reader Lease。
2. 一个 Reader Lease 只属于一个 Grant，且只能被释放一次。
3. 多个 Grant 可以持有同一 Resident Claim 的不同 Reader Lease。
4. Resident Claim 不允许同时存在独占写 Grant。
5. Window/Candidate/Output 不允许跨 Grant 共享。
6. ACTIVE Lease 只能在 Fence 确认后释放。
7. UNKNOWN Lease 永不由普通完成路径释放。
8. Claim 有 Reader Lease 时不能进入可回收状态。
9. 一个 Grant 的释放不改变其他 Grant 的 Lease。
10. 多 lane 授权要么全部成功，要么没有任何 Lease/Grant 发布。
11. 多 Reader 不增加物理 Allocation 字节数。
12. 任何未知状态都不能通过普通清理流程被当作已完成。

## 11. 测试矩阵

### PhysicalLedger 单元测试

- 一个 Resident 注册多个 Reader。
- Reader Lease ID 重复。
- 版本、tenant、worker_epoch 不匹配。
- 非 Resident、非 HBM、retiring、quarantine Claim 拒绝注册。
- Reader 上限。
- AUTHORIZED 取消释放。
- ACTIVE 无 Fence 释放拒绝。
- ACTIVE Fence 确认释放。
- UNKNOWN 保留 Reader 且阻止回收。
- 一个 Reader 释放后其他 Reader 仍存在。
- 最后一个 Reader 释放后才允许回收。
- holders 与 readers 同时存在时仍阻止回收。

### GrantGroup 测试

- 两个 Grant 共享同一 Resident Claim 成功授权。
- 两个 Grant 的独占 Window 冲突仍然拒绝。
- Resident 与 Candidate/Window 交叉冲突拒绝。
- 多 lane 授权失败时无部分 Reader Lease。
- Grant A 结束后 Grant B 仍持有有效 Reader Lease。
- A 取消不影响 B。
- A 未 Fence 时不能释放 A 的 Lease，也不能回收共享 Resident。
- Group unknown 按保守策略隔离所有 live lanes。
- 每个 Grant 只结算自己的 ServiceLedger。

### 单 Grant 回归

- `authorize_resident` 创建 Reader Lease。
- 未启动 cancel 正确释放。
- 正常 finish 等待 Fence 后释放。
- 其他 Grant 共享读取时 settle 不要求全局 Reader Set 为空。
- 旧的独占 Window/Candidate 路径行为不变。

### 并发压力与 GPU Replay

- 多线程并发注册/释放同一 Resident。
- 注册与 request_retirement 竞争。
- start 与 cancel 竞争。
- Fence 完成与 unknown 竞争。
- 重复确认、重复释放、stale Grant。
- 真实 CUDA Replay 验证 Lease 直到 Event/Fence 完成后才释放。
- 故障注入验证未知完成不会误回收。

## 12. 实施拆分与验收门

| 子阶段 | 实施内容 | 通过条件 |
|---|---|---|
| U4.6-A | ReaderLease 类型、Claim Reader Set、PhysicalLedger 原子 API | Ledger 单测通过 |
| U4.6-B | 单 Grant `authorize_resident` 接入 Reader Lease | 单 Grant 回归通过 |
| U4.6-C | GrantGroup 共享 Resident 授权与独立释放 | Group 正常/异常测试通过 |
| U4.6-D | 并发竞争、未知完成和回收压力测试 | 无越权释放、无提前回收 |
| U4.6-E | 真实 CUDA Replay | Fence 前后资源状态证据完整 |

每个阶段分别报告设计、代码、单测、集成、GPU 验收状态。CPU 测试通过不得表述为 CUDA 验收通过。

## 13. 本阶段完成定义

U4.6 只有在以下条件全部满足时才算工程完成：

- Reader Lease 实现并被单 Grant 与 Group 两条路径共同使用。
- 共享 Resident 的授权、释放、未知状态和回收保护具备原子性。
- 所有上述单测、并发测试通过。
- 真实 CUDA Replay 证明 Fence 前不释放 Reader Lease。
- 代码和实验结果固定到可复现 Git SHA。

当前文档仅定义设计，不代表代码已实现或测试已通过。
