# U5 / U6 / U7 研究路线与验收规范

- 文档状态：研究路线基线（Planning Baseline），不是实现完成报告
- 日期：2026-12-10
- 文档编写前的代码基线：仓库 `AURORAIST/memt`，分支 `main`，检查到的 HEAD：`4f4c4b516423eac4b4533f21f8345d5648167bac`
- 前置阶段：U4 NativeDispatch / Session 事务 / 在线服务验收尚需完成真实接入与端到端验收
- 总原则：先固定测量口径，再实现采集器；先得到可复现数据，再形成性能和论文结论

---

## 0. 编号与范围约定

### 0.1 编号

U5、U6、U7 是三个完整研究阶段：

| 阶段 | 名称 | 要回答的问题 |
|---|---|---|
| U5 | 资源成本与执行性能评估 | 一份矩阵记忆实际占用多少资源，访问、更新、搬运和版本失效分别付出多少成本？ |
| U6 | 多租户公平与资源回收 | 多个用户共享有限资源时，如何避免大租户挤压小租户，并在压力下以较小损失回收资源？ |
| U7 | 完整实验、消融与论文 | 前两阶段的机制是否带来可重复、可解释的收益，哪些研究假设成立？ |

U5.6、U5.7 是 U5 内部的工作包，不是独立研究阶段：

- U5.6：在线 HTTP 验收与受限 HBM 实验。
- U5.7：CUDA Timeline / Nsight Systems 分析。

### 0.2 GMMR 与 MemT 的职责边界

本路线同时涉及底层矩阵记忆运行时和上层 MemT 服务，但不把两者混为一谈。

**GMMR / matrix-memory 层负责：**

- 算法无关的矩阵状态管理、Page / Segment / Tile；
- HBM / Host / SSD 间的驻留、搬运和资源记账；
- Version、Lease、事务、原子发布、失败回滚；
- 给上层提供可验证的资源状态和执行结果。

**MemT / 服务调度层负责：**

- Session / Tenant 的归属和请求调度；
- 用户配额、闲置资源借用、借用归还；
- 多租户公平性目标和回收策略；
- 将服务级请求映射到 GMMR 的资源与事务接口。

因此，U6 的公平策略属于 MemT / 服务调度层，不要求 GMMR 核心变成多租户公平调度器。GMMR 只需提供正确、可查询、可保护、可回收的底层资源原语。

### 0.3 第一轮实验边界

第一轮 U5/U6 实验采用 **Memory-only**：

- 只统计 MemT 矩阵记忆及其 Page / Tile / Transaction 路径；
- 不把 SGLang KVCache 纳入资源池，不把 KV 命中率混入 Memory 指标；
- KVCache、Prefix Cache、HiCache 等作为后续系统联合实验或外部基线，单独报告；
- Patch / Model-Version 变化必须纳入 Memory 版本失效实验，因为它直接影响记忆对象的可用性和重建成本。

这样可以先回答矩阵记忆管理本身的成本与正确性，不让 KVCache 容量和调度噪声掩盖结果。

---

## 1. U4 到 U5 的前置验收门

U5 的性能结论必须建立在真实服务路径和事务语义之上。单元测试通过不等于真实服务接入完成；CPU 集成通过也不等于 CUDA 端到端通过。

进入正式 U5 性能实验前，U4 至少满足以下条件：

| 前置项 | 必须证明的内容 | 证据要求 |
|---|---|---|
| NativeDispatch 服务接入 | 真实请求进入 NativeDispatch，并走到预期 NativeGroup / Tile 执行路径 | 在线服务日志、请求级 trace、结果校验 |
| Session 独立事务 | Session A 的 publish / abort 不影响 Session B；并发更新不会串写或错误发布 | 并发集成测试、故障注入、版本断言 |
| 在线 HTTP 验收 | 通过真实 HTTP API 完成创建、更新、查询、提交和错误处理 | 自动化 HTTP 验收程序及机器可读报告 |
| 受限 HBM | 在明确的 Managed HBM Pool 上运行，容量不足时正确等待、回收或回退，不越界、不破坏已发布状态 | 固定预算实验、峰值记账、正确性断言 |
| CUDA Timeline | 区分 CPU 调度、DMA、Kernel、Fence、Commit，验证真实重叠而不是仅凭逻辑字节推断 | Nsight Systems trace 与分析报告 |

U4 的上述门未通过时，可以开发 U5 的离线账本、工作负载和分析工具，但不得把尚未接入的服务路径写成端到端实验结果。

---

# 2. U5：资源成本与执行性能评估

## 2.1 研究目标

U5 不只是测一次请求有多快，而是建立可审计的资源成本账本，回答：

1. 一份逻辑矩阵记忆在 HBM、Host、SSD 分别占用多少物理资源？
2. Page / Tile 驻留、复用和调度减少了多少真实数据搬运？
3. 一次成功更新、一次读取、一次恢复、一次回滚分别产生多少成本？
4. Patch / Model-Version 变化后，多少记忆页失效，需要搬运或重建多少数据？
5. 在固定 HBM 预算下，GMMR 管理路径相对独立保存、FIFO、LRU 等简单路径的成本差异是什么？

U5 的交付不是“某个策略更快”的口头结论，而是同一工作负载、同一资源预算、同一正确性要求下的可复现实测数据。

## 2.2 U5.1：Resource Cost Ledger

建立统一资源事件账本。建议先采用 JSONL 事件流，后续再按实验规模汇总成 Parquet / CSV。

每条事件至少包含：

| 字段 | 含义 |
|---|---|
| run_id / workload_id | 实验运行和工作负载标识 |
| tenant_id / session_id | 归属用户与 Session |
| model_version / patch_id | 模型版本与补丁版本 |
| object_id / logical_version | 记忆对象和逻辑版本 |
| page_id / tile_id | 物理页与逻辑 Tile 标识 |
| resource_id / resource_tier | 物理分配 ID 与 HBM / Host / SSD 层级，用于分配/释放配对和占用时间积分 |
| transaction_id | 事务关联标识 |
| event_type | allocate、release、pin、unpin、H2D、D2H、SSD read/write、kernel、commit、abort、invalidate、rebuild、transform、sample 等 |
| resource_tier | 分配/释放/采样事件对应的物理层级 |
| source_tier / destination_tier | 数据源层与目标层 |
| bytes | 本事件涉及的字节数 |
| start_ns / end_ns | 单调时钟时间戳 |
| active / locked / in_flight | 是否处于不可回收保护状态 |
| status / reason | 成功、失败、回退及原因 |
| policy / scheduler | 本次运行的管理和调度策略 |

账本必须遵守以下规则：

- 逻辑分配、物理分配、数据搬运、Kernel 访问和事务发布是不同事件，不能互相代替；
- 释放和回收必须记录实际释放的字节数，不能只记录策略选择结果；
- 失败事务的临时分配、搬运和回滚成本单独记账；
- 同一个 PageVersion 的多次引用不能重复计为多份物理分配；
- 逻辑 H2D / D2H 计数不能直接宣称为 PCIe 实际流量，实际链路流量需要硬件计数器或 Timeline 证据；
- 时间戳统一使用单调时钟，跨进程记录需要明确时钟域和同步方式；每个事件还要记录 timing_scope，区分主机执行、主机提交、同步等待和 GPU 实际执行。
- HBM 分配/释放事件用于精确积分；Host / SSD 若以周期快照采样，必须单独报告采样积分与采样周期，不能伪装成逐次分配事件。

## 2.3 U5.2：资源成本数学模型

先保留多维资源成本向量，不急着用任意权重合成一个总分。

### 资源占用时间

\[
C_{\mathrm{HBM}}=\int_0^T M_{\mathrm{HBM}}(t)\,dt
\]

\[
C_{\mathrm{Host}}=\int_0^T M_{\mathrm{Host}}(t)\,dt,\qquad
C_{\mathrm{SSD}}=\int_0^T M_{\mathrm{SSD}}(t)\,dt
\]

单位统一为 Byte·Second。离散采样时按相邻采样点的占用值积分，并报告采样周期与误差边界。

### 物理资源放大率

\[
A_{\mathrm{peak}}=
\frac{\mathrm{PeakPhysicalBytes}}
{\mathrm{PeakLogicalLiveBytes}}
\]

分母和分子必须使用同一对象范围、同一时间窗口。除峰值外，还要报告平均放大率和 HBM Byte·Second，避免单个峰值掩盖长期占用。

### 搬运成本

分别统计：

- H2D bytes、D2H bytes；
- Host 内部复制 bytes；
- SSD read bytes、SSD write bytes；
- 搬运次数、批次数、平均批量；
- 每次成功逻辑更新对应的搬运字节数。

### 执行与事务成本

分别统计：

- GPU Kernel time、CPU scheduling time；
- DMA / copy 时间；
- Fence / synchronization 时间；
- Transaction prepare、commit、abort、rollback 时间；
- 元数据操作数量、锁等待时间和元数据内存占用；
- 读取、更新、恢复的 p50 / p95 / p99 延迟及吞吐。

### 单次有效操作成本

\[
C_{\mathrm{op}}=
\frac{\mathrm{RunResourceCost}}
{\mathrm{SuccessfulLogicalOperations}}
\]

失败尝试和回滚成本仍计入分子；只有成功完成且通过正确性检查的逻辑操作计入分母。另行报告失败率和失败事务的平均损失，避免通过丢弃失败请求美化结果。

## 2.4 U5.3：工作负载生成器

固定随机种子、输入矩阵内容、更新序列和运行配置，使同一 workload 可以在不同策略下重放。已新增 `matrix_workloads.py`，生成带 SHA-256 清单的 JSONL 操作轨迹；新增 `runtime_workload_replay.py`，可在 CPU Runtime 上真实执行 Fixed / Append / Resize / Sparse / Local / Full 操作并逐读校验、最终全量校验，输出 ResourceCostLedger。Patch 当前按 workload marker + 全矩阵重建事务模拟，尚未调用 inference PatchInvalidator；CUDA 运行与真实性能测量仍待 GPU 验收。

变量按阶段逐步引入，不做一开始就不可解释的全因子组合：

| 变量 | 第一轮设置 | 后续扩展 |
|---|---|---|
| Managed HBM Pool | 固定 1 GiB | 256 MiB、512 MiB、2 GiB 等容量敏感性 |
| 用户数 U | 先 1，再 2 / 4 / 8 / 16 | 更多租户与不同权重 |
| 记忆规模 m | 小、中、大三档 | 长尾和重尾分布 |
| 更新模式 | 固定、局部更新 | append、resize、稀疏更新、全量更新 |
| 访问频率 f | 低、中、高 | Zipf / 热点访问 |
| Patch 频率 p | 无 Patch 基线，再低频和高频 | 多版本连续更新 |
| 活跃 / 锁定比例 | 低比例基线 | 中高比例与突发变化 |
| 负载形态 | steady | burst、恢复风暴、并发更新 |
| 资源层级 | HBM + Host | 增加 SSD 后备 |

1 GiB 指 GMMR 可管理的实验池上限，不代表整张 GPU 只有 1 GiB，也不包含模型权重或 KVCache。实验必须同时记录 GPU 实际可用显存、运行时预留和 Managed Pool 的边界。

## 2.5 U5.4：对照基线

所有基线使用相同输入、相同总资源预算、相同正确性要求和相同运行次数。

| 基线 | 定义 | 目的 |
|---|---|---|
| Independent Memory | 每个 Session 独立管理，不共享 Page Residency / 资源协调 | 衡量独立保存的成本 |
| FIFO | 共享资源池，按 FIFO 规则选择可回收对象 | 最简单的共享池基线 |
| LRU | 共享资源池，按最近访问选择可回收对象 | 常见缓存策略基线 |
| MemT existing path | 当前 MemT 会话记忆执行路径 | 现有系统路径基线 |
| GMMR managed path | 使用 Page / Version / Lease / Transaction 管理的路径 | 完整管理机制 |

调度机制消融单独成组，不能与资源管理基线混在一个表里：

- FIFO vs VABP vs VE-VABP；
- 单槽 vs 双槽；
- Residency off vs on；
- COT off vs on；
- 单独机制 vs 组合机制。

每组消融必须确认目标机制真实触发，并报告同预算、同输入下的正确性和实测开销。

## 2.6 U5.5：采集、汇总与统计

交付一个统一 runner，完成配置固化、启动、预热、执行、账本采集、正确性检查、结果归档和绘图。

最低要求：

- 每个配置至少进行多次独立重复；报告均值、标准差和置信区间；
- 随机化或轮换不同基线的执行顺序，减少温度、时钟和共享 GPU 负载偏差；
- 分离冷启动、稳态、突发和恢复阶段；
- 同时保存原始事件账本和汇总结果；
- 失败运行也保留配置、错误和资源事件，不静默删除；
- 所有图表能从原始结果重新生成。

## 2.7 U5.6：在线 HTTP 与受限 HBM 验收

目标是证明真实服务路径在有限资源下仍然正确，而不只是离线模拟器能运行。

验收场景：

1. 多个 Session 通过 HTTP 并发创建和更新记忆；
2. 同一 Session 连续更新，另一个 Session 同时读取；
3. 注入请求取消、Kernel 失败、事务 abort 和资源不足；
4. 在固定 Managed HBM Pool 下触发真实回收、等待或回退；
5. 检查所有已发布版本完整，不能观察到新旧页面混合；
6. 请求结束后检查临时 Lease、锁、Page 和事务资源是否正确释放；
7. 输出逐请求 trace、资源账本和机器可读验收报告。

验收程序必须断言结果，不能只检查 HTTP 200。至少检查逻辑输出、版本号、事务状态、资源上限、回滚结果和跨 Session 隔离。

## 2.8 U5.7：CUDA Timeline / Nsight Systems

目标是回答“时间花在哪里、搬运与计算是否真的重叠”。

Timeline 至少区分：

- CPU：请求调度、候选选择、元数据锁、事务协调；
- GPU：Kernel launch、Kernel execution；
- DMA：H2D、D2H；
- 同步：Event、Fence、Stream wait；
- 发布：Candidate 完成、Commit、Version publish。

需要比较 FIFO / VABP / VE-VABP、单槽 / 双槽、Residency on / off 的时间线。

最终报告：

- 真实 H2D / D2H 时间和字节数；
- Kernel 时间；
- CPU 调度与元数据开销；
- 可重叠区间和实际 overlap ratio；
- 因同步、依赖或资源不足产生的空泡；
- Timeline 与账本中逻辑事件的对应关系。

没有 Timeline 或硬件计数器支持时，只能报告逻辑搬运量和调度估算，不得声称真实 DMA 流量或计算搬运重叠。

## 2.9 U5 完成标准

- Resource Cost Ledger 字段和事件语义固定，并有单元测试；
- 逻辑分配、物理分配、搬运、Kernel、事务成本可以分别统计；
- 固定 1 GiB Managed HBM Pool 的 Memory-only 实验可重复运行；
- 至少完成 Independent、FIFO、LRU、MemT existing path、GMMR managed path 的同预算比较；
- Patch / Model-Version 失效与重建成本有独立测量；
- 在线 HTTP、受限 HBM 和 CUDA Timeline 结果分别归档；
- 不把 CPU 测试、逻辑字节计数或 CI 正确性通过写成真实 GPU 性能结论。

---

# 3. U6：多租户公平与资源回收

## 3.1 研究目标

U6 回答：多个用户共享有限矩阵记忆资源时，如何避免大租户长期占用资源、挤压小租户；资源不足时，如何回收最少造成重建损失的页面？

U6 使用 U5 已经测得的资源成本和重建成本。没有实测成本前，不实现复杂预测器。

## 3.2 U6.1：多租户资源模型

资源归属树：

~~~text
Physical Resource Pool
├── HBM
├── Host
└── SSD
    └── Tenant / User
        └── Session
            └── Model Version / Patch
                └── Memory Object
                    └── Page / Segment / Tile
~~~

叶子必须对应真实可计量、可保护、可搬运、可回收的资源单元。逻辑对象不能直接冒充物理分配。

每个 Page / Segment 需要能够追溯：

- 所属 Tenant / Session；
- 所属 Memory Object 和 Model-Version / Patch；
- 物理层级、实际字节数；
- 当前 Version 和 Residency；
- active、locked、in-flight、borrowed 状态；
- Lease owner、borrower、expiry；
- 最近访问、访问频率和实测重建成本。

## 3.3 U6.2：配额模型

先使用静态权重配额，不引入动态学习。

设可管理预算为：

\[
P_{\mathrm{budget}}=P_{\mathrm{pool}}-P_{\mathrm{runtime\ reserve}}
\]

Tenant i 的权重为 w_i，则：

\[
Q_i=P_{\mathrm{budget}}\cdot
\frac{w_i}{\sum_j w_j}
\]

第一轮所有 Tenant 等权，之后再测试不同权重。

Tenant 使用量 A_i 包含其拥有的 HBM 页面，不因页面 active / locked 而从账本中消失。active、locked 和 in-flight 只影响页面能否被回收，不改变资源归属。

必须分别统计：

- quota：租户理论权益；
- usage：租户实际拥有的资源；
- reclaimable：当前允许回收的资源；
- borrowed：从其他租户闲置权益借来的资源；
- protected：active、locked、in-flight 或状态未知而不能驱逐的资源。

状态未知的 GPU 操作或未确认完成的异步事件一律隔离保护，不得因超时推测其已经安全释放。

## 3.4 U6.3：闲置资源借用

借用只使用暂时未使用的权益，不改变资源所有权。

定义租户 i 的闲置权益：

\[
S_i=\max(0,Q_i-A_i)
\]

可借用闲置权益：

\[
B_{\mathrm{idle}}=\sum_i S_i
\]

物理空闲容量另行统计：

\[
B_{\mathrm{free}}=
\max(0,P_{\mathrm{budget}}-\sum_i A_i)
\]

两者不是同一个概念：前者描述租户未使用的配额，后者描述当前没有被占用的物理预算。

每次借用必须创建 Lease，至少包含：

- lender、borrower；
- Page / Segment ID 和字节数；
- 创建时间、过期时间、续租次数；
- owner demand / revoke 状态；
- 归还结果和归还延迟。

借用不允许永久化。资源所有者提出需求时，借用方必须归还、迁移或释放借用页面；不得阻塞所有者长期取回自己的权益。

## 3.5 U6.4：资源保护与回收顺序

以下资源禁止直接驱逐：

- 正在执行的 Kernel 仍可能访问的页面；
- active / locked 页面；
- 未完成事务的读写集合；
- 尚未完成 Fence / Event 确认的异步传输；
- 状态未知或归属不确定的页面。

回收顺序先采用简单、可解释的规则：

1. 释放已经过期且不再使用的借用资源；
2. 所有者提出需求时，优先归还其被借出的闲置资源；
3. 回收超出自身配额的可回收页面；
4. 仍然不足时，才考虑配额内页面，并明确记录公平性损失和等待时间。

每一步都必须重新验证 Page 状态，不能用候选生成时的旧状态直接执行驱逐。

## 3.6 U6.5：最小伤害回收

使用 U5 实测数据构造最小伤害分数。对可回收页面 v：

\[
D(v)=P_{\mathrm{reuse}}(v,H)\cdot C_{\mathrm{rebuild}}(v)
\]

\[
S(v)=\frac{D(v)}{B_{\mathrm{reclaim}}(v)}
\]

其中：

- P_reuse(v,H)：页面在预测窗口 H 内再次被访问的概率；
- C_rebuild(v)：恢复该页面的实测成本，包括必要的读取、传输、重算和延迟；
- B_reclaim(v)：本次能够真实释放的字节数；
- S(v)：单位释放字节对应的预期重建损失。

在满足租户归还和配额约束的候选集合内，优先选择 S(v) 较小的页面。

第一版只使用最近访问时间、访问频率和 U5 实测重建成本，不训练预测模型。无法可靠估计 P_reuse 的候选必须标记为未知，并采用保守策略。

回收必须是可验证的状态转换：候选、保护检查、Lease revoke、迁移或释放、账本确认。只有确认释放后才能把字节数计入 reclaimed bytes。

## 3.7 U6.6：公平性指标

至少报告：

| 指标 | 定义 / 用途 |
|---|---|
| Quota Attainment | 租户实际可用资源相对其配额的达成程度 |
| Borrow Utilization | 闲置配额被借用的比例 |
| Borrow Return Latency | 所有者提出需求后，借用资源实际归还所需时间 |
| Jain Fairness Index | 多租户服务量分配是否均衡 |
| Wait p95 / p99 | 租户等待资源的尾延迟 |
| Reclaim Count / Bytes | 回收次数和真实释放字节数 |
| Recompute Loss | 回收后重建的字节、时间和计算量 |
| Starvation | 租户长时间无法取得服务的次数和持续时间 |

Jain 指数：

\[
J(x)=\frac{(\sum_i x_i)^2}{n\sum_i x_i^2}
\]

主公平性实验采用受控、相同 offered load；x_i 为满足延迟 SLO 的有效服务吞吐除以租户权重 w_i。异构负载另外报告 offered/completed 比率，不能把不同需求规模直接混成一个公平性数字。

配额达成率、Jain 指数和尾延迟必须同时报告。单独提高 Jain 指数但让所有租户都变慢，不算系统收益。

## 3.8 U6.7：多租户压力与饥饿测试

固定总资源池，逐步增加 Tenant 数和负载倾斜：

- 等权、等负载；
- 等权、大租户突发；
- 不同权重、相同负载；
- 热点租户持续访问；
- 小租户间歇访问；
- 借用资源后所有者突然恢复需求；
- 高 active / locked 比例；
- Patch 更新造成一批页面同时失效；
- 并发事务和资源回收同时发生。

对照组：

1. 无配额；
2. 静态配额，不允许借用；
3. 配额 + 闲置借用；
4. 配额 + 借用 + FIFO / LRU；
5. 配额 + 借用 + 最小伤害回收。

每组使用相同总预算、相同请求序列和相同租户权重。至少验证：没有跨租户越权、没有驱逐受保护资源、所有者能在限定时间内收回借出资源、小租户不会无限期饥饿。

## 3.9 U6 完成标准

- Tenant 资源账本与 GMMR 物理资源账本可以对齐；
- 配额、借用、Lease 过期、撤销和归还均有状态机与测试；
- active / locked / in-flight / unknown 资源不会被错误回收；
- 最小伤害策略使用 U5 的真实重建成本，而不是未经验证的手工常数；
- 多租户压力测试有基线、重复运行、尾延迟、公平性和重建损失报告；
- 公平机制只在 MemT / 服务层实现，不侵入 GMMR 算法无关核心。

---

# 4. U7：完整研究实验、消融与论文

## 4.1 研究假设

U7 不以继续增加模块数量为目标，而是验证以下假设：

| 假设 | 需要的证据 |
|---|---|
| H1：统一矩阵记忆管理可以降低或更可控地管理资源成本 | U5 同预算资源账本与基线比较 |
| H2：Version Residency 能减少重复数据搬运 | Residency on / off 的真实搬运与 Timeline |
| H3：VABP / VE-VABP 在受限 HBM 下改善可执行 Tile 的选择效率 | 同预算调度消融、等待和实际搬运 |
| H4：双槽执行能够隐藏部分搬运与计算时间 | CUDA Timeline 中真实重叠区间和端到端延迟 |
| H5：Patch-aware Version 管理能阻止旧版本误读，并降低不必要的重建 | Patch 注入、失效范围、恢复成本和零陈旧读取断言 |
| H6：配额和闲置借用能缓解大租户挤压小租户 | U6 公平性、尾延迟和饥饿数据 |
| H7：最小伤害回收能降低重建损失 | 与 FIFO / LRU 在同一压力轨迹下比较 |

每个假设必须有可否定的指标。只展示成功案例，不足以支持论文结论。

## 4.2 实验组

### A. 资源成本实验

- Independent / FIFO / LRU / MemT existing / GMMR managed；
- 固定 1 GiB Managed HBM Pool；
- 扫描矩阵大小、更新模式、用户数和访问频率；
- 统计 HBM / Host / SSD Byte·Second、搬运、Kernel、事务和延迟。

### B. 调度与执行消融

- FIFO / VABP / VE-VABP；
- 单槽 / 双槽；
- Residency off / on；
- COT off / on；
- 单机制 / 组合机制。

必须使用同预算、同输入、同事务正确性条件，并证明每个被消融的机制确实触发。

### C. Patch / Version 失效实验

- 单次 Patch；
- 连续 Patch；
- Patch 影响全部页面；
- Patch 只影响部分页面；
- Patch 与并发读取、更新、恢复交错；
- 比较全量重建、按影响范围重建和可复用页面路径。

主要指标：失效页数、失效字节数、可复用页比例、重建字节数、重建时间、首次可服务延迟、陈旧版本读取次数。陈旧版本读取必须为 0，否则该组性能数据无效。

### D. 多租户公平实验

采用 U6 的五组策略比较，报告配额达成、借用利用率、归还延迟、Jain 指数、Wait p95 / p99、回收损失和饥饿时间。

### E. 系统联合压力实验

将多租户并发、独立 Session 事务、Patch 更新、受限 HBM、请求取消、GPU 故障、长时间运行和资源排空组合起来。

联合压力只在 A-D 单项机制正确后执行，避免故障来源无法定位。

## 4.3 消融与报告规则

- 每个实验固定配置文件、模型版本、Patch ID、输入数据和随机种子；
- 每个实验保存原始事件、汇总 JSON、日志、环境信息和 Git SHA；
- 所有基线使用同一资源预算；
- 所有运行先通过正确性检查，失败结果不能用于性能排名；
- 报告均值、方差、置信区间和异常运行；
- 逻辑搬运量、硬件实际流量、GPU Kernel 时间和端到端延迟分开呈现；
- 任何“加速”“降低开销”“提高容量”结论必须能追溯到原始数据和复现命令。

## 4.4 论文结构建议

1. Introduction：矩阵记忆管理的问题与研究动机；
2. Background：MemT、矩阵状态、有限 HBM 和现有 serving 路径；
3. Problem Formulation：资源成本、版本失效和公平性问题；
4. System Architecture：GMMR 与 MemT 的职责边界；
5. Resource Cost Model：账本、资源时间成本和搬运成本；
6. Execution and Transaction：Page / Tile、Residency、VABP、双槽与原子发布；
7. Version Invalidation：Patch 变化、版本隔离和重建；
8. Multi-Tenant Fairness：配额、借用、归还和最小伤害回收；
9. Implementation：真实服务接入和实现代价；
10. Evaluation：U5 / U6 的完整实验、基线与消融；
11. Discussion：适用范围、局限和未来扩展。

仓库现有 PAPER_STORY.md 仍保留了较早的“Session Memory Manager / KV 与 Memory 放置”论文叙事。它可以作为历史材料，但不能自动视为本路线已经确认的论文主张。U7 开始前必须根据 U5/U6 的真实结果统一论文主线，明确哪些旧实验仍可复用、哪些指标不属于本轮 Memory-only 结论。

## 4.5 结果不支持假设时的处理

- 若 GMMR managed path 没有降低资源成本：保留正确性和可组合性贡献，不宣称成本优势；
- 若 VABP 只降低估算搬运字节而没有降低实际时间：只报告选择策略和逻辑流量结果，不宣称加速；
- 若双槽 Timeline 没有真实重叠：不宣称流水线收益，定位同步或资源瓶颈；
- 若 Patch 不能保证零陈旧读取：暂停性能比较，先修复版本正确性；
- 若配额和借用不能避免小租户饥饿：重新设计公平策略，不用平均吞吐掩盖尾部问题；
- 若最小伤害回收不优于 FIFO / LRU：如实报告，不为复杂策略保留没有证据的复杂度。

## 4.6 U7 完成标准

- 所有核心假设都有可复现的实验结果；
- 有完整基线、消融、Patch 失效和多租户公平数据；
- 原始事件账本、配置、日志、绘图脚本和结果文件归档；
- 关键性能结论有真实 GPU / Timeline 证据；
- 论文中的每个数字都能追溯到运行 ID 和 Git SHA；
- 形成论文初稿、限制说明和复现实验说明。

---

# 5. 现有仓库资产如何复用

本路线不是推翻已有实验代码，而是明确复用边界。

| 现有资产 | 已覆盖内容 | U5/U6/U7 中的处理 |
|---|---|---|
| memt/inference/tools/experiments/cost_probe.py | 会话级 prefill、KV capture/restore、Memory capture/restore 与 footprint 测量 | 保留为服务级成本探针；不能替代 Page / Tile 级 Resource Cost Ledger |
| memt/inference/tools/experiments/workloads.py | 合成 Session 与 TraceLab 轮次形状重放 | 复用确定性生成方式，扩展矩阵尺寸、更新模式、Patch 和租户负载 |
| memt/inference/tools/experiments/policy_model.py | 基于实测成本拟合 KV / Memory / recompute 的会话级阈值 | 保留为上层放置成本模型；不作为 U5 矩阵运行时成本模型 |
| memt/inference/tools/experiments/p1_pressure.py、E1-E8 | 现有 Session Memory serving、容量压力、恢复和基线实验 | 作为既有服务层实验；与 Memory-only 矩阵管理实验分开报告 |
| docs/research/U4_5_* | U4.5 服务入口、VABP / 双槽和消融设计 | 作为 U4 接入与执行机制的设计证据，真实验收状态仍以实际运行记录为准 |
| memt/docs/COST_MODEL.md | 既有 Session Memory 成本模型 | 保留；新 U5 模型补足矩阵页、搬运、事务和资源时间成本 |

特别注意：现有 cost_probe 的测量对象和本路线 U5 的测量对象不同。不能把会话级 KV / Memory crossover 结果直接当成 GMMR Page / Tile 管理收益。

---

# 6. 总体依赖顺序与工作包

~~~text
U4 真实服务闭环
  ├── NativeDispatch 真实请求路径
  ├── Session 独立事务发布 / abort 隔离
  └── HTTP 正确性、受限 HBM、CUDA Timeline 验收
            |
            v
U5 资源成本与性能
  ├── U5.1 Resource Cost Ledger
  ├── U5.2 数学模型与指标口径
  ├── U5.3 矩阵工作负载生成器
  ├── U5.4 同预算基线
  ├── U5.5 采集、汇总、绘图
  ├── U5.6 在线 HTTP / 受限 HBM
  └── U5.7 CUDA Timeline
            |
            v
U6 多租户公平与回收
  ├── U6.1 Tenant 资源模型
  ├── U6.2 配额
  ├── U6.3 闲置借用
  ├── U6.4 Lease 归还与保护
  ├── U6.5 最小伤害回收
  ├── U6.6 公平性指标
  └── U6.7 多租户压力与饥饿测试
            |
            v
U7 完整实验、消融与论文
~~~

具体实施顺序：

| 顺序 | 工作包 | 交付 |
|---|---|---|
| 0 | 固定本路线文档 | U5/U6/U7 的问题、范围、指标和验收标准 |
| 1 | 完成 U4 服务接入门 | NativeDispatch、Session 事务、HTTP 正确性证据 |
| 2 | U5.1 | Ledger 事件 Schema、事件语义和单元测试 |
| 3 | U5.2 | 资源成本计算器与指标定义 |
| 4 | U5.3 | 可重复的矩阵 Memory workload |
| 5 | U5.4-U5.5 | 基线 runner、账本采集、汇总与绘图 |
| 6 | U5.6-U5.7 | 受限 HBM、HTTP 和 CUDA Timeline 实验 |
| 7 | U6.1-U6.4 | Tenant 账本、配额、借用与 Lease 状态机 |
| 8 | U6.5-U6.7 | 最小伤害回收、公平性指标和压力测试 |
| 9 | U7 | 完整基线、消融、结果分析和论文初稿 |

## 7. 全阶段工程纪律

1. 每个工作包先写接口和不变量，再实现。
2. 每次代码改动后运行对应测试，并推送到约定分支；不得只报告“已完成”而没有提交和测试证据。
3. 每份验收报告明确区分：设计完成、代码实现、单元测试、CPU 集成、真实 HTTP、真实 CUDA、性能统计。
4. 不把模拟器结果当作 GPU 实测，不把逻辑搬运字节当作硬件实际流量。
5. 每个实验记录 Git SHA、模型 / Patch 版本、GPU、驱动、CUDA、SGLang 版本、资源预算和运行配置。
6. 先跑小规模可复现基线，再逐步扩大规模；不先引入复杂预测器或动态启发式。
7. 不因某项指标好看而删除失败、回滚、饥饿或尾延迟数据。
8. 若结果不支持假设，缩小论文主张，而不是通过改变指标口径掩盖结果。

---

## 8. 当前状态与下一项任务

| 项目 | 状态 |
|---|---|
| U5/U6/U7 总体研究路线 | 本文固定 |
| U4 NativeDispatch 服务级真实接入 | 待验收 |
| U4 Session 独立事务真实发布 | 待验收 |
| U5.1 Resource Cost Ledger | 核心实现与 CPU 验收完成：JSONL Schema、HBM / Host 分配释放、SSD 读写、三层占用采样、Page Residency、TransferBatch、Kernel、Commit / Abort、Patch invalidate/rebuild/transform 事件、独立 CLI smoke runner；Python 3.11/3.12/3.13 CPU CI 与 Lint 通过，GPU job 仍待运行 |
| U5.2 成本计算器 | 第一版已实现：exact / sampled Byte·Second、峰值占用、H2D/D2H/SSD IO 字节、事务结果、时延分位数、每次成功 Commit 成本向量；CPU CI 三版本通过。逻辑/物理放大率暂不报告，等待 logical-live-byte 事件口径 |
| U5.2.2 同预算基线 Runner | 第一版已实现：同一确定性 Page trace 重放 Independent / FIFO / LRU 参考模型、MemT PagedStatePool 和真实 GMMR Runtime；逐臂输出 JSONL、成本报告、正确性与配置归档。Python 3.11/3.12/3.13 CPU CI 均通过（每版 902 passed、28 skipped；Lint 通过）；真实 CUDA 路径仍待 GPU Job 验收 |
| U5.3 矩阵工作负载生成器 | 已有确定性热/冷页面访问 Trace；矩阵规模分布、更新模式、Append / Sparse / Resize 和 Patch 频率工作负载待扩展 |
| U5.4-U5.5 基线与采集工具 | 第一版基线 Runner 已交付；重复实验、置信区间、完整绘图和真实 CUDA / HTTP 采集待补 |
| U5.6 HTTP 与受限 HBM | 待真实验收 |
| U5.7 CUDA Timeline | 待真实 GPU 分析 |
| U6 | 等待 U5 成本口径稳定后实现 |
| U7 | 等待 U5/U6 数据后开展 |

**下一项开发任务：U5.2.3 真实 CUDA 基线验收，然后扩展 U5.3 工作负载。**

在 GPU runner 上分别运行可容纳 MemT 固定页池的预算和会触发 GMMR Page Residency eviction 的受限预算；校验 MemT / GMMR 实际设备路径、上传字节、驱逐次数、资源账本配对和输出正确性。当前三版本 CPU CI 与 Lint 已通过，但真实 CUDA baseline 仍未验收。随后扩展 U5.3 的矩阵大小分布、局部更新、Append / Resize / Sparse 与 Patch 工作负载。U5.1.4 的在线 HTTP 验收也仍需单独完成。


---

## 7. 实施进度补充（2026-12-10）

本节是代码进度记录，不修改上文的研究目标和验收门。

- U5.1-U5.3 已有账本、成本报告、确定性工作负载与双路径 Replay；Inference Patch Replay 走真实 COW / Invalidation / Rebuild 路径。
- U5.7 已有 Nsight SQLite 分析器与 NVTX 区间采集代码；真实 CUDA Timeline 仍需目标 GPU 运行证据。
- U5.4 固定预算 HBM pressure runner 已提交；当前 CPU smoke 只证明正确性与受限池行为，CUDA 压力数据仍待目标 GPU 采集。
- U5.6 在线 HTTP 端到端验收仍未完成，必须保留为明确证据缺口，不能写成 U5 全部验收通过。
- U6 已有旧的请求公平调度与 TenantPool quota/admission 基础；它们不是 Page 级借用 Lease，也不是最小伤害回收。
- 新增 [U6 实施设计](U6_IMPLEMENTATION_DESIGN_CN.md)，明确现有模块复用边界、物理 Page 归属、保护状态、Lease 状态机、回收协议与 U6.1-U6.7 实施顺序。
- U6.1 初始代码已新增 `runtime/tenant_resources.py`：唯一物理 resource_id 去重、Tenant 所有权、borrower 标记、active/locked/in-flight/unknown 保护、确认释放、资源账本事件导入和租户聚合快照。该注册表当前是服务层归属视图，尚未自动接管 GMMR PageManager 的分配/释放；后续接入必须以已确认物理事件为准。
- U6.2 已新增 `runtime/tenant_quota.py`：静态权重配额按整数 Byte 精确分配，余数稳定分配；输出 owned / borrowed-in / borrowed-out / protected / reclaimable / idle / over-quota 资源视图。
- U6.3 已新增 `runtime/tenant_leases.py`：ACTIVE / REVOKE_REQUESTED / OVERDUE / RETURNED Lease 状态机；过期不会强制释放，归还必须通过页面 inactive / unlocked / no-in-flight / known 状态检查。
- U6.4 已新增 `runtime/tenant_reclaim.py`：只读最小伤害回收规划，先过滤保护页，再按借用归还、超配额和显式允许的配额内回收分组；已知成本按单位回收字节预期损失排序，未知成本保守后置。当前仅生成计划，不执行物理释放。
- U6.5 已新增 `runtime/tenant_reclaim_executor.py`，复用 GMMR `ResidencyAuthority.reclaim_selected()` / 原生 `PageResidencyManager.evict()`，按 generation-qualified resource_id 精确回收并核对 DevicePool 与 PhysicalLedger 确认；Host/SSD 和真正的跨租户底层借用仍不在本阶段验收范围。
- U6.6 已新增 `runtime/tenant_fairness.py`：统计 quota attainment、demand satisfaction、Jain demand-satisfaction、borrow-in/out、Lease return latency、admission wait 和重建损失归因。U6.7 需由真实多租户负载提供输入，当前 Reporter 不代替实验。
- U6.3 访问路径补充：BorrowLeaseManager 的 begin/end access 与 GMMR ResidencyAuthority / StateCoordinator 已连接；跨租户只读 resident Page 访问需要 ACTIVE、未过期 Lease，并在 DeviceLease Fence 完成后归还访问计数。物理 Page owner 不变，跨租户写入不在范围内。
- U6.7 第一条端到端实验路径已新增 `memt/inference/tools/experiments/tenant_fairness_experiment.py`：固定 DevicePool、两租户 Page、无 Lease 拒绝、Lease 授权只读、owner demand/revoke、Fence 后归还、U6.5 确认物理回收，并对比 baseline/borrowed demand-satisfaction。该 runner 仅是控制路径 smoke，不是完整多租户公平性实验矩阵。

后续执行原则：U5.6 的在线验收可独立补齐，不阻塞 U6 服务层开发；但 U7 正式性能结论必须补齐对应的真实服务和 GPU 证据。不要为了等待 CI 或单元测试排队而停止独立设计与实现工作。

- U6.7.1 已新增确定性多租户 workload matrix 生成器：2/4/8/16 Tenant × steady/burst/Zipf，记录 seed、权重、请求需求、Page ID 和 SHA-256；仅生成实验输入，不声称已经执行真实竞争或测得公平性。下一步将这些 trace 接入真实共享资源执行路径。


### U6.7.2：真实共享资源 Replay（实现已提交，等待 CI）

- 新增 `tenant_fairness_replay.py`：一个共享 Runtime、DevicePool、PhysicalLedger，逐条执行 tenant-tagged trace。
- 跨租户读取通过 BorrowLeaseManager 授权，底层 ResidencyAuthority 读完成后执行 revoke/return。
- 输出逐请求 outcomes 与汇总指标；Jain 指数按实际成功服务字节 / trace demand 计算。
- Replay 结束后调用 ReclaimPlanner + TenantReclaimExecutor，验证真实页面回收。
- 明确为 serial control-path replay，不报告并发公平性、队列等待或 GPU 吞吐。
- 增加跨租户 owner 映射，避免 steady trace 只命中请求者自己的页。
- 下一步 U6.7.3：并发到达、Admission/DRR 事件时间线与真实等待统计；之后才开展 2/4/8/16 租户的并发公平性矩阵。


### U6.7.3：DRR 到达竞争（已实现，等待 CI）

- Workload trace 新增确定性 `arrival_ns`，steady 模式按租户数成批同时到达，burst 模式按 8 个请求成批到达。
- Replay 将待选请求全集交给真实 `StateCoordinator.choose()`，由真实 deficit 状态决定下一个 Grant。
- `ResidencyAuthority.read(preselected=True)` 复用已选 Grant，不重复调用单请求 choose。
- 逐请求输出 queue_wait_ns，并分别汇总各租户等待分布。
- 限制：Coordinator 当前仍是 single-outstanding-grant；这是并发到达竞争，不是并发执行。U6.7.4 需扩展 Coordinator 的多 Grant 状态机，再测执行重叠。

- 每条 outcome 增加 dispatch_index、选择时队列深度、eligible tenant 数和 Coordinator deficit 前后快照，便于审计 DRR 选择轨迹。


### U6.7.4：多 Grant 并发状态机设计（设计完成，待实现）

- 设计基线：[`U6_7_4_CONCURRENT_GRANT_STATE_MACHINE_CN.md`](U6_7_4_CONCURRENT_GRANT_STATE_MACHINE_CN.md)。
- 首版限定 immutable resident read；不直接复用最多两个 native-update lane 的 GrantGroup。
- 核心：每 Grant 独立 ServiceLedger / 状态 / Fence；DRR upper-credit reservation 防止在途额度超卖；resident reader set 支持同页只读共享并保护 reclaim；Grant-local unknown 与设备级完整性故障分层隔离。
- 阶段：A 纯状态机与账本；B Resident read sharing；C 异步执行/Fence；D Replay A/B 与目标 GPU 验收。
- 当前只有设计文档，代码实现和测试尚未开始。U6.7.3 仍为同时到达竞争、串行 Grant 执行。


### U6.7.4-A：多 Grant 账本（代码已提交，待 CI）

- 新增 `choose_batch()` / `GrantBatch`，最多 8 个独立 lane。
- 每租户 upper-credit reservation 进入 DRR effective deficit，防止同一 Deficit 被多个在途选择重复使用。
- 独立 ServiceLedger、授权、事件表、取消/完成/结算；实际 Deficit 仅按确认工作量结算。
- 批量授权先验证后绑定，物理 claims 不允许 lane 间共享。
- 新增状态机单测；尚未完成真实并发执行、共享 resident reader set、Lease in-flight 计数和 CUDA Fence。
