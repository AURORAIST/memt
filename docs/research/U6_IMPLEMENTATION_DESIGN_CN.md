# U6 实施设计：租户物理资源归属、配额借用与最小伤害回收

- 状态：Implementation Design Baseline
- 范围：MemT 服务层；GMMR 核心保持算法无关
- 前置：U5 ResourceCostLedger / CostReport；现有 TenantPool、TenantQuota、FairAdmission
- 原则：先建立可审计的物理页归属与保护状态，再实现借用 Lease、回收执行和公平性策略
- 明确限制：本设计的第一阶段登记真实物理资源身份，但不擅自接管 PageManager 的驱逐决策；只有后续完成驱逐回调、Fence 和实际释放确认后，才能报告 reclaimed bytes。

## 1. 现有实现与缺口

仓库已有以下能力，U6 不重复实现：

| 现有模块 | 已有能力 | U6 的补足 |
|---|---|---|
| `runtime/tenancy.py::TenantPool` | Tenant / Session / Request 归属、资源字节 admission、静态 reservation、共享 remainder 借用上限、超时拒绝、ticket release | 物理 Page 级所有权、borrower/lease 身份、owner-demand revoke、真实归还延迟 |
| `runtime/server/fairness.py` | HTTP admission FIFO + tenant round-robin；ready request tenant round-robin | 资源配额公平与页面回收公平；不把请求公平误当作资源公平 |
| `runtime/matrix/ledger.py` | 逻辑对象/请求/租户成本和共享物理 residency 的去重 Byte·Second | 将 GMMR ResourceCostLedger 的物理 Page 事件映射到 Tenant / Session / Object |
| `matrix_memory/observability/resource_ledger.py` | 物理分配、搬运、事务和采样事件 | 将物理资源 ID 与租户归属、保护状态、Lease 关联 |

不能将 TenantPool 的 ResourceTicket 当作物理 Page：ticket 是 admission 额度凭证；一张物理 Page 可能被多个逻辑引用共享，必须以唯一 resource_id 去重。

## 2. U6 分层

~~~text
MemT Fair Resource Controller
  ├── TenantQuotaPolicy       静态权重/保留配额
  ├── TenantResourceRegistry  真实物理 Page 归属与保护状态
  ├── BorrowLeaseManager      借用、owner demand、revoke、return
  ├── ReclaimPlanner          生成候选与最小伤害排序
  ├── ReclaimExecutor         调用底层迁移/释放接口并等待 Fence
  └── FairnessReporter        quota / Jain / wait / reclaim / loss
          |
          | 只调用已验证的接口
          v
GMMR Resource Runtime
  ├── ResourceCostLedger
  ├── PageResidency / PageManager
  ├── Lease / Fence / Transaction
  └── confirmed physical release
~~~

U6 不把 Tenant/Fairness 策略塞进 GMMR；GMMR 提供物理资源事实和安全操作，MemT 决定谁可以使用、何时归还和回收谁。

## 3. 资源归属模型

物理页用 `resource_id` 唯一标识，记录：

- `tenant_id`：资源所有者，不因借用而改变；
- `borrower_tenant_id` / `lease_id`：临时使用者和 Lease；
- `session_id / object_id / page_id / logical_version`：逻辑来源；
- `tier / bytes / residency`：真实物理层级、字节数和驻留状态；
- `active / locked / in_flight / state_unknown`：回收保护；
- `last_access_ns / access_count`：确定性复用信号；
- `rebuild_cost_ns`：U5 测得的重建代价；未知必须显式为 None。

唯一物理 Page 只计一次物理用量。共享逻辑引用可另做 logical attribution，但不能把共享 Page 复制计入物理占用。

保护规则：`active OR locked OR in_flight OR state_unknown` 即不可回收。未知状态默认保护；不能因等待超时推断 GPU 已完成。

## 4. 配额语义

静态权重配额按可管理预算计算：

`Q_i = floor(P_budget * w_i / sum(w))`

余数按 tenant_id 排序分配，保证总配额精确等于预算。第一版权重固定，运行中不动态重平衡。

区分：
- owned_usage：tenant 所拥有的物理资源，包括借给其他租户的资源；
- borrowed_usage：tenant 临时使用但不拥有的资源；
- protected_usage：不可回收的 owned bytes；
- reclaimable_usage：状态已知且无保护标记的 owned bytes；
- free_bytes：当前没有物理分配的预算；
- idle_quota：max(0, quota - owned_usage)。

借用只使用 idle_quota，且不改变所有权。物理 free bytes 与 idle quota 不可混为一谈。

## 5. Borrow Lease 状态机

~~~text
ACTIVE
  └── owner demand / expiry
        v
      REVOKE_REQUESTED
        ├── borrower releases / migrates + fence complete
        │       v
        │     RETURNED
        └── deadline reached without proof
                v
             OVERDUE (still protected; no force-free)
~~~

Lease 字段：lease_id、resource_id、owner、borrower、bytes、created_ns、expires_ns、revoke_requested_ns、returned_ns、state、reason。

超时只会标记 overdue 并阻止新的借用；绝不强制释放仍被使用或状态未知的资源。归还延迟从 owner demand 到确认 return 计算。

## 6. 最小伤害候选排序

第一版不用训练模型。对可回收 Page：

`reuse_probability = min(1, access_count / max(1, observation_window_accesses))`

如果没有可信观察窗口，概率为 unknown，采用保守优先级而非填入 0。

`expected_loss_ns = reuse_probability * rebuild_cost_ns`

`damage_per_byte = expected_loss_ns / reclaimable_bytes`

在同一回收优先级组内，按 damage_per_byte 升序、last_access_ns 升序、resource_id 字典序稳定排序。unknown rebuild cost / probability 的候选放在已知低损失候选之后，不能被伪装成零成本。

优先级组：
1. 已确认过期且已返回的借用页；
2. owner demand 下可归还的借用页；
3. 超出 owner quota 的普通可回收页；
4. 配额内页面（只有显式允许公平性降级时才进入）。

## 7. 回收执行协议

Planner 只输出带 generation/version 的候选，不释放资源。Executor 必须：
1. 重新读取 Page 状态和 generation；
2. 拒绝 active / locked / in-flight / unknown；
3. 对 borrowed Page 先 revoke Lease；
4. 调用 GMMR 的迁移或 release API；
5. 等待相关 stream/event/fence 完成；
6. 读取实际物理资源账本，确认 resource_id 已释放；
7. 仅在确认后增加 reclaimed_bytes；
8. 任一步失败都保留资源归属与保护状态，记录失败原因。

因此 `candidate_bytes`、`requested_bytes` 和 `reclaimed_bytes` 是三个不同指标。不得把计划回收字节当成真实释放字节。

## 8. 分阶段实施顺序

| 工作包 | 交付 | 依赖 |
|---|---|---|
| U6.1 | TenantResourceRegistry：物理 Page 归属、去重计量、保护状态、tenant snapshot | U5 Ledger |
| U6.2 | 静态权重配额计算器，与现有 TenantPool reservation/admission 对齐 | U6.1 |
| U6.3 | BorrowLeaseManager：创建、owner demand、revoke、return、overdue | U6.1/U6.2 |
| U6.4 | ReclaimPlanner：保护过滤、优先级组、最小伤害排序 | U6.1/U6.3 |
| U6.5 | ReclaimExecutor：真实 GMMR release/migrate + Fence + 账本确认 | U4/U5 真实资源接口 |
| U6.6 | FairnessReporter：quota attainment、borrow return latency、Jain、wait、recompute loss | U6.1-U6.5 |
| U6.7 | 固定预算多租户竞争、突发与饥饿实验 | U6.1-U6.6 |

## 9. 第一阶段验收边界

U6.1 只证明资源归属、唯一物理页去重、保护状态与租户快照正确。它不声称完成借用、驱逐或公平性提升。

U5 的在线 HTTP 端到端验收仍是单独的 U5.6 证据缺口；它不阻止先实现 U6 的服务层策略，但 U7 不得把缺失的 HTTP/GPU 验收写成已完成。


## 10. 已落地代码（持续更新）

- U6.1：`runtime/tenant_resources.py` 已实现物理 resource_id 去重、tenant owner、borrower 归属、保护状态、confirmed release、ResourceCostLedger allocation/release/pin/unpin 事件导入和租户快照。
- U6.2：`runtime/tenant_quota.py` 已实现静态权重配额整数分配（配额总和精确等于预算，余数按 tenant_id 稳定分配）以及 owned / borrowed-in / borrowed-out / protected / reclaimable / idle / over-quota 视图。
- U6.3：`runtime/tenant_leases.py` 已实现 ACTIVE / REVOKE_REQUESTED / OVERDUE / RETURNED 状态机。过期不会强制释放；确认归还必须先由 ResourceRegistry 验证 active、locked、in-flight 和 unknown 状态均已清除。
- 上述模块是 MemT 服务层策略与归属账本，不直接驱逐 GMMR 页面。U6.4 将实现只读 ReclaimPlanner；U6.5 再通过真实 GMMR 释放接口执行，二者严格分开。

- U6.4：`runtime/tenant_reclaim.py` 已实现只读 ReclaimPlanner：按 returned-lease / over-quota / opt-in in-quota 分组，排除 active / locked / in-flight / unknown / leased 页面，并按实测 rebuild cost 与复用概率估算单位回收字节损失。输出明确标记 `execution_performed=false`，不调用 GMMR 驱逐接口。


## 11. U6.5 物理回收执行接入

U6.5 复用 GMMR 已有的 `ResidencyAuthority` 和 `PageResidencyManager.evict()`，不在 MemT 中自行关闭 DeviceBuffer。

新增：
- `runtime/matrix/residency_authority.py`
  - `resident_inventory()`：在 GMMR manager / physical ledger / DevicePool 的锁保护下，输出 PageVersion → generation-qualified HBM extent 的权威映射。
  - `reclaim_selected()`：重新验证 Tenant owner、resource_id、generation、物理分配、claim、grant、holders、active leases；只对完全匹配的单个页面调用原生 `manager.evict()`。之后核验 PageVersion 索引、DevicePool allocation 和 PhysicalLedger claim 均已消失。
- `runtime/tenant_resources.py`
  - 增加 `page_version_id` 与 `physical_generation`，不再只依赖含义不明确的 page_id。
- `runtime/tenant_reclaim_executor.py`
  - `sync_inventory()` 将 GMMR 权威物理库存同步到 MemT Registry；已知页面从 GMMR 库存消失但没有本执行器确认记录时，保留为 unknown，不擅自删除。
  - `execute(plan)` 只接受完整 ready plan；逐页重新验证；由 GMMR 物理释放确认后才调用 Registry.release_confirmed 并累计 reclaimed_bytes。
  - 任何身份变化、活动 Lease、保护状态或释放失败都进入 failures，不计入 reclaimed_bytes。
- `tests/inference/runtime/test_tenant_reclaim_executor.py`
  - 覆盖真实 GMMR CPU DevicePool 页面回收、计划后新增 Lease、计划后页面被其他路径驱逐的 stale plan。
  
执行边界：
- 当前 U6.5 仅对已由 `ResidencyAuthority` 管理的 HBM resident replicas 开放。
- Host / SSD backing allocation 还没有统一的 generation-qualified Page retirement adapter，不能套用 HBM `manager.evict()`；这些层仍保持只读/不可回收，待对应存储层提供确认释放接口后再接入。
- 当前 GMMR resident ownership 归属于 backing tenant。跨租户借用尚未与底层 Page lease 身份绑定，因此任何带有 MemT borrower Lease 的 Page 都被保护，不会由 U6.5 直接回收。
- 本阶段不宣称 GPU 执行已验收；CPU integration test 证明调用链和物理分配账本闭环，CUDA CI / 目标 GPU 仍需补充证据。


## 12. U6.6 公平性与损失报告

新增 `runtime/tenant_fairness.py`：

- 配额达成率：`min(owned_bytes / quota_bytes, 1)`，quota 为零时记为 null。
- 需求满足率：`min((owned_bytes + borrowed_in_bytes) / demand_bytes, 1)`，无需求时记为 null。
- Jain 指数只对正需求 Tenant 的需求满足率计算，避免把无需求租户误判为饥饿。
- 分别输出 owned / borrowed-in / borrowed-out / over-quota / idle-quota。
- 输出 admission wait count / mean / p95。
- 输出 Lease return mean / p95，使用 Lease 持久化的 revoke_requested_ns 与 returned_ns 计算。
- 输出每租户 reclaimed_loss_ns；此值必须由实验或实际重建计量提供，Reporter 不会把预测损失冒充实测损失。

指标边界：Jain demand-satisfaction 不等于 GPU-time fairness，也不代表已经完成真实多租户竞争实验。它是资源需求满足度的统计指标；U6.7 需要用固定预算的真实竞争负载采集输入数据。


## 13. U6.3 → GMMR 借用访问授权补充

为避免 Lease 仅作为 MemT 账本标签、实际却无法跨租户读取，本轮补上了受控访问路径：

- `BorrowLeaseManager.begin_access()`：校验 ACTIVE、未过期、resource_id、owner、borrower 与 registry 绑定；将页面标记 active / in-flight。
- `ResidencyAuthority.attach_borrow_lease_manager()`：只接受具备 begin/end access 的受信任 Lease 管理器。
- `ResidencyAuthority.read(..., borrow_lease_id=...)`：同租户读取不变；跨租户读取必须提供 Lease ID，并由 LeaseManager 在申请 GMMR PageDeviceLease 前授权。
- `StateCoordinator.authorize_resident(..., borrow_lease_id=...)`：仅对受信任 ResidencyAuthority 已验证的跨租户 query Grant 开放委托身份；物理 Claim 和 allocation 的 owner 始终保持原 Tenant。
- GMMR DeviceLease 关闭、reap 且确认无底层 lease 后，才调用 `BorrowLeaseManager.end_access()`。
- owner demand / overdue 后拒绝新访问；存在 active access 时不允许 confirm_return。
- Lease 返回后，原 owner 可通过 U6.5 Executor 回收同一个 generation-qualified 物理 extent。

这不是把物理资源转移给 borrower：它只是一个有期限、可撤销的只读访问委托。当前实现只覆盖 immutable resident Page read，不允许 borrower 写入、发布新 PageVersion 或取得物理所有权。跨租户写操作仍需独立的 COW/事务授权设计。


## 14. U6.7 第一条端到端实验路径

新增 `memt/inference/tools/experiments/tenant_fairness_experiment.py`：

1. 固定 512-byte DevicePool，创建两个独立 Tenant 所有的真实 PageVersion。
2. 先测 baseline：borrower 可读取自己的 Page，但没有 Lease 时跨租户读取 owner Page 必须拒绝。
3. 用 BorrowLeaseManager 建立 owner→borrower Lease。
4. borrower 通过 ResidencyAuthority + StateCoordinator 对 owner 的 immutable resident Page 执行真实只读访问。
5. 记录 Lease 活跃期间的 owned / borrowed-in / borrowed-out 和 demand satisfaction，比较 baseline 与 borrowed 情况。
6. owner 发起 demand，拒绝后续 borrower 新访问；等当前 GMMR DeviceLease Fence 后确认 Lease 返回。
7. 通过 U6.5 Executor 回收 owner 的精确物理 Page，确认 DevicePool 与 PhysicalLedger 释放。

当前这是两租户端到端控制路径实验，不是完整公平性论文实验。U6.7 完整矩阵仍需增加 tenant count、权重、容量压力、Zipf/突发/稳态访问、重复试验和置信区间；当前 runner 的 CPU 时间不是 GPU 性能，CUDA 模式也不声称吞吐结果。


## U6.7.1 多租户实验输入矩阵

新增 `tenant_fairness_workloads.py`，生成 2/4/8/16 Tenant × steady/burst/Zipf 的确定性 JSONL 输入，每个 case 固定 seed、steps、page_count、demand_multiplier 和权重向量，并记录 SHA-256。输出明确标注为 workload specification，不含测量结果。下一步必须把 tenant-tagged 请求接入共享 DevicePool 下的真实 Admission/Lease/Reclaim 路径，再统计公平性；不能用生成器本身的访问分布冒充系统实验结果。


## U6.7.2 Replay trace ownership contract

The U6.7.1 trace now carries an explicit physical-page owner (\`page_owner_tenant_id\`) and stable \`request_id\` in every event. Page ownership is deterministic: \`page_owner_tenant_id = tenants[page_id % tenant_count]\`. \`tenant_id\` is the requester, not an inferred owner. This distinction is required to separate owner reads from cross-tenant borrowed reads in the replay adapter. The trace remains input-only: it does not assert that a lease was granted, that admission succeeded, or that a page was resident.

The replay runner must consume each event in \`seq\` order against one shared Runtime / DevicePool / PhysicalLedger. Same-owner reads use the owner path; cross-owner reads must acquire a real BorrowLease and call \`ResidencyAuthority.read(..., borrow_lease_id=...)\`, then request owner return and confirm only after the GMMR fence. Admission, physical residency, lease lifecycle, reclaim receipts, and wait samples must be captured from runtime outcomes. If the runner is serial, the report must say \`execution_mode=serial\` and must not claim concurrent scheduling fairness or throughput.


## U6.7.2：共享 Runtime 的真实多租户 Replay

新增 `tools.experiments.tenant_fairness_replay`，将带有请求租户与物理页所有者的 trace 接入一个共享 Runtime / DevicePool / PhysicalLedger。每个租户的矩阵页通过原生 PageResidencyManager 驻留；同租户读取直接走 ResidencyAuthority，跨租户读取必须创建 BorrowLease，并在读取完成、底层 DeviceLease fence 后请求归还并确认归还。

Replay 输出逐请求 `outcomes.jsonl` 和汇总 `summary.json`。需求字节、成功服务字节、Jain demand-satisfaction index 均按实际请求结果统计；另执行一次 ReclaimPlanner + TenantReclaimExecutor，确认真实 GMMR 页面退役。

当前实现是确定性串行 Replay，明确标记 `execution_mode=serial`。它验证共享物理资源、跨租户授权、Lease 生命周期和回收闭环，不代表并发调度公平性、独立 admission queue wait 或 GPU 吞吐。后续 U6.7.3 再加入并发到达与调度时间线。


U6.7.2 workload correction：物理页归属映射使用 `(page_id + 1) % tenant_count`，避免 steady trace 中 requester 与 owner 因相同的取模规则完全重合，导致没有真实跨租户借用样本。生成器测试会固定验证该映射；burst/Zipf 模式则自然产生同租户与跨租户请求混合。


## U6.7.3：DRR 并发到达竞争 Replay

Trace 新增确定性的 `arrival_ns`。Replay 将同一到达时刻的请求组成待调度队列，把全部待选 `Operation` 交给真实 `StateCoordinator.choose()`，并通过 `ResidencyAuthority.read(..., preselected=True)` 执行被选中的请求。因此没有另造一个影子 DRR 算法。

每条请求记录 enqueue 到 grant selection 的真实队列等待时间，并与读操作端到端延迟分开统计。当前 StateCoordinator 的状态机只允许一个 outstanding grant，所以本阶段验证的是**同时到达竞争 + 真实 DRR 选择 + 串行 Grant 执行**，不是并行 Kernel 执行，也不声称已实现 grant 执行期间的新请求异步到达。后续需要先扩展 Coordinator 的并发 Grant 状态机，才能测真正重叠执行。

每条结果还记录 `dispatch_index`、选择时队列深度、可选租户数，以及 Coordinator 选择前后的 deficit 快照，便于复核实际 DRR 决策，而不是只看最终等待时间。


## 15. U6.7.4 多 Grant 并发状态机设计基线

设计文档：[`U6_7_4_CONCURRENT_GRANT_STATE_MACHINE_CN.md`](U6_7_4_CONCURRENT_GRANT_STATE_MACHINE_CN.md)。当前 Coordinator 的单个 `_grant` / `_state`、共享 ServiceLedger 和 resident claim 单值 `grant` 是并发瓶颈；已有 GrantGroup 仅是最多两个 native-update lane 的显式原子组，不能直接视作通用并发读。U6.7.4 首版限定 immutable resident read，采用每 Grant 独立账本、upper-credit 预留、resident reader set、独立 Fence 和分层失败隔离。实施拆分为 A 纯状态机、B resident read sharing、C 异步 Fence、D Replay/GPU 验收。当前仅完成设计，尚未实现或测试。


## 16. U6.7.4-A：多 Grant 账本首个实现切片

新增 `StateCoordinator.choose_batch()` / `GrantBatch`，实现最多 8 个独立 lane、upper-credit reservation、独立 ServiceLedger、原子批量授权和逐 lane settle。测试已补充，但 CI 仍待确认。该切片不代表异步执行或 CUDA 并发，Resident Read Sharing 与 Fence 并发仍属于 U6.7.4-B/C。
