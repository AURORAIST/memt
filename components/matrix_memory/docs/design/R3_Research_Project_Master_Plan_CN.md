# R3 完整研究项目设计与实验准入总文档

> 本文是 R3（VABP：Version-Aware Bounded-Pool Planning）的项目总控文档。
> 它统一研究问题、当前实现、预分析证据、已发现风险、处理方案、实验矩阵、
> 结果决策和正式实验准入条件。本文冻结前，不启动正式性能实验。

## 0. 当前状态与总原则

### 0.1 项目当前状态

当前统一开发分支：`research/r4.2-prep-a`（从最新 `research/r3-unified-vabp` 创建，并承接 R4.1 坐标范围改动）。

本次审查基线：R3.4c 之后的代码与文档；预分析模型脚本位于
`benchmarks/preanalysis/vabp_trace_model.py`）。

| 工作项 | 当前状态 | 能否作为正式实验依据 |
|---|---|---|
| R3.3c Task 层与 Tile 层联合调度 | 已实现；此前已有本地运行记录 | 只能证明对应代码路径，不代表 R3.4 CUDA |
| R3.4a VABP 接入双槽 Page Pipeline | 已实现，完成源码审查 | 不能据此声称 CUDA 已验收 |
| R3.4b CUDA 数值与生命周期验收 | 当前仓库没有可核对的通过记录 | 否，待目标 GPU 验收 |
| R3.4c 故障回滚与共享版本测试加固 | 测试代码已提交 | 未运行前不能算通过 |
| R3.5 性能测量协议 | 已有初版文档 | 需要按本文补齐 |
| R3.5 结果决策矩阵 | 已有初版文档 | 需要按本文补齐 |
| VABP 预分析 Trace Model | 已完成沙盒模型，并加入可复现脚本 | 只用于设计检查，不是 GMMR 结果 |
| R3.5 四模式 Benchmark Runner | 尚未实现 | 否 |
| R3.5 CUPTI 非对称传输校验 | 现有 tracer 不支持 | 否 |
| R3.5 真实 CUDA 性能与物理重叠 | 尚无当前 R3.4/VABP 结果 | 否 |
| Task Ready Window 独立收益 | 尚未单独测量 | 否 |
| R4.1 MemT Native VABP Integration | 两仓库代码与测试已提交；已迁入 `research/r4.2-prep-a` | 只能作为集成实现证据，不能替代 CUDA 验收 |
| R3.5-Prep-A G1 | 不可变索引实现与回归测试通过；剩余 best-fit 区间模拟成本尚未单独量化 | 功能验收通过；CPU 微基准待 Prep-B |
| R3.5-Prep-A G2 | Serial / Pipeline 共用坐标 Deferred Queue；全扫描、有限终止、R4 坐标边界回归通过 | 已通过全量 pytest 验收 |
| R3.5-Prep-A G3 | Task 窗口扫描、后缀可行性证明与 DAG 约束回归通过 | 已通过全量 pytest 验收 |
| R3.5-Prep-C 软件验收 | pytest、静态检查、编译、Coverage、MkDocs Strict、Package / Twine | 已通过；421 项、1 skipped、Coverage 88% |

### 0.2 推进原则

1. **先把设计、代码、验收和结果解释准备完整，再做正式性能实验。**
2. 正确性、资源约束、搬运收益、物理重叠和端到端加速是五种不同证据，不能互相替代。
3. 先使用确定性、可解释的最小策略；不为了让结果变好而临时添加预测、价值函数或参数启发式。
4. 每个实验必须有正向控制、负向控制、失败诊断和结果后的下一步。
5. 任何未运行的测试、未采集的 GPU Timeline、未实现的 Runner 都必须明确标为 pending。
6. 本阶段不研究多用户公平性，也不做跨进程并发调度。

## 1. 研究目标与边界

### 1.1 研究问题

在有限 GPU HBM / DevicePool 中，一个矩阵任务会被分解成多个输出 Page Tile。
每个 Tile 依赖一个或多个不可变 PageVersion。不同 Tile、不同 Task 可能重复读取
相同 PageVersion；但 FIFO 顺序可能使热 PageVersion 被反复驱逐和重新上传。

R3 研究的问题是：

> 在不改变矩阵语义、PageVersion 读取语义和事务发布语义的前提下，能否根据
> 当前真实资源状态，对依赖就绪的 Task 和 Tile 做有界、确定性的重排，减少不必要
> 的 PageVersion 物化和 H2D 搬运，并与已有双槽异步 Page Pipeline 正确组合？

### 1.2 当前研究范围

- 一个 Runtime、一个 GPU、一个执行批次。
- 一个用户的一份矩阵状态；不研究多用户公平和租户配额。
- 资源受限的 DevicePool / PageResidencyManager。
- 读取不可变 PageVersion Snapshot。
- 输出 Page 互相独立、写集合不重叠、算子确定且无副作用。
- 当前 PageOutputPlan 以完整物理 Page 作为输出单位。
- Tile Pipeline 深度当前为 1 或 2。
- Task 是顺序执行和提交；R3 的 Task Scheduler 只重排合法执行顺序，不并行执行多个 Task。
- CPU Backend 用于确定性参考和资源逻辑测试；性能结论必须来自真实 CUDA。

### 1.3 明确不声称的能力

当前实现不能被描述为：
- 任意大小逻辑 Tile 的通用分解器（当前 Adapter 路径要求 Tile Shape 与 Page Shape 一致）。
- 多 Task 并行执行器。
- 多用户公平调度器。
- 任意混合 Map/Reduce/Page DAG 的完整 Live Task Scheduler（当前 LiveTaskScheduler 仅在全 Page 批次启用）。
- 已证明 H2D、Compute、D2H 物理重叠的 CUDA 调度器。
- 在所有工作负载上都优于 FIFO 的通用优化器。

## 2. 系统架构与当前算法

### 2.1 统一执行链

```text
Semantic Contract
  ├─ 输入矩阵与不可变 Snapshot
  ├─ 输出 Page 写集合
  ├─ 每个输出 Page 的完整 ReadRegion
  ├─ 确定性、无副作用的 Kernel
  └─ 合法依赖 / Task DAG
          |
          v
Task Ready Window
  ├─ 只选择依赖已满足的 Task
  ├─ 读取当前已发布的 PageVersion
  └─ 不模拟尚未 Commit 的未来版本
          |
          v
Resource Observation
  ├─ DevicePool 空闲区间与碎片
  ├─ VALID / UPLOADING PageVersion
  ├─ 活跃 Page / Device Lease
  ├─ 运行中 Tile 的输出与 Scratch 占用
  └─ 对齐后的联合分配可行性
          |
          v
Resource-Aware Task Selection
  ├─ 排除已知无法启动的候选
  └─ 比较有界 Tile Prefix 的缺失 PageVersion 字节
          |
          v
Resource-Aware Tile Selection
  ├─ 对当前 Ready Window 重新观察资源
  ├─ 排除当前资源状态下不可执行的 Tile
  ├─ 最小缺失输入字节优先
  └─ 原 Ready 顺序作为稳定 Tie Break
          |
          v
Existing Page Execution
  ├─ FIFO Serial / VABP Serial
  └─ FIFO Pipeline-2 / VABP Pipeline-2
          |
          v
Drain → Transaction Commit → 新 PageVersion 发布
```

### 2.2 组件职责

| 组件 | 负责什么 | 不负责什么 |
|---|---|---|
| Semantic Contract / PageOutputPlan | 描述输出 Page、完整输入 ReadRegion、物理 PageVersion | 不证明任意算子都允许重排 |
| VABPPlanner | 验证 Task 依赖图，生成合法确定性顺序 | 不负责物理资源分配 |
| LiveTaskScheduler | 在依赖就绪 Task 中选择一个任务 | 不并行执行 Task，不模拟未来 Commit |
| ResourceObservation | 对当前 DevicePool / Residency 做只读快照 | 不预留、不分配、不驱逐资源 |
| Tile Selector | 过滤不可执行 Tile，并按缺失字节选择 | 不拥有 Lease、Stream 或 Transaction |
| PageOutputPipeline | H2D、Compute、D2H、Pinned Staging、Event、Lease 生命周期 | 不发布 PageVersion |
| Transaction | 暂存候选输出、失败回滚、一次性 Commit | 不决定调度顺序 |

### 2.3 当前 Tile 选择规则

对当前 Ready Window 中的 Tile (t)，先执行资源可行性过滤：

[
mathcal{E} = {t in W mid operatorname{obstruction}(t, O)=arnothing}
]

再对每个候选计算当前观察下缺失的唯一输入 PageVersion 字节：

[
C(tmid O)=
sum_{vin operatorname{UniqueInputs}(t)}
mathbf{1}[v
otin O.operatorname{availableVersions}]
cdot operatorname{bytes}(v)
]

选择：

[
t^* = argmin_{tinmathcal{E}}(C(tmid O),operatorname{readyIndex}(t))
]

其中 `availableVersions` 包括当前仍有效的 VALID 与 UPLOADING 副本。
同一 PageVersion 的在途上传可被后续 Tile 复用。

这是局部贪心策略，不是全局最优调度，也不预测未来访问频率。

### 2.4 正确性不变量

1. 每个输入绑定到明确的不可变 Snapshot / PageVersion。
2. Kernel 只读输入视图，不得修改或保留借用视图。
3. 每个输出 Page 必须被完整初始化，且每个输出坐标只写一次。
4. 被重排的 Tile 必须满足算子声明的独立性和无副作用约束。
5. Page / Device Lease 必须覆盖异步 H2D、Compute、D2H 的真实使用生命周期。
6. Pipeline 只暂存输出，不发布新版本。
7. 一个 Page Task 的所有 Tile 成功 Drain 后，Transaction 才能 Commit 一次。
8. Task 失败时，该 Task 的所有已暂存输出一起回滚；此前已 Commit 的 Task 不会自动回滚，因此 Batch 不是 Batch-Atomic。

## 3. 研究假设与需要回答的问题

| 假设 | 预期成立条件 | 反例 / 负向控制 | 需要的证据 |
|---|---|---|---|
| H1：Tile 级 VABP 可减少重复输入物化 | 热 PageVersion 工作集超过有效驻留容量，且复用出现在 Ready Window 内 | 已分组访问、唯一输入、热集全部驻留 | Residency 上传计数/字节 + CUPTI H2D 字节 |
| H2：Task 级 VABP 可减少跨 Task 重复物化 | 多个依赖就绪 Task 共享 PageVersion，FIFO 顺序交错 | 无复用 DAG、依赖链 | Task 顺序、PageVersion 复用、H2D 字节 |
| H3：双槽 Pipeline 可形成物理重叠 | H2D、Compute、D2H 都有足够持续时间，且 GPU 支持并发 | 极短 Kernel、纯 Host 开销 | CUPTI/Nsight 时间线 |
| H4：重排收益可能转化为端到端加速 | 节省的传输位于关键路径，且调度开销较小 | 搬运减少但 Compute 主导 | 同步 Wall Time + Selection Time |
| H5：VABP 的收益有明确适用边界 | 局部性与资源压力同时存在 | 数据唯一、已分组、热集可驻留 | 正反工作负载对照 |
| H6：资源观测能排除当前不可行候选 | 观察与实际分配器状态一致，外部资源变化受控 | 碎片、外部 Lease、Scratch 压力 | 阻塞原因、真实分配结果、回滚状态 |

正式论文不得把 H1、H3、H4 合并成一个笼统的“加速”结论。

## 4. 预分析：沙盒 Trace Model 的发现

### 4.1 模型用途和假设

可复现脚本：`benchmarks/preanalysis/vabp_trace_model.py`。

该模型只验证调度规则和正负控制是否有区分能力，不运行 GMMR，也不模拟真实 GPU。

假设：
- 64 个 Tile，每个 Tile 读取一个 1 MiB 输入 PageVersion。
- 每个在途 Tile 占用一个 1 MiB 输出槽。
- FIFO 使用 LRU。
- VABP 在当前 Ready Window 内优先选择已驻留 / 上传中的 PageVersion；若没有命中则选 Ready 顺序最靠前的候选。
- 所有 Page 大小相同，忽略 Workspace、Scratch、对齐碎片和外部分配。
- Pool 与 Residency 共同决定**Pipeline 满深度时的最大输入 Page 数**：

\[
C_{\mathrm{input,max}}=\min(C_{\mathrm{residency}}, C_{\mathrm{pool}}-D_{\mathrm{pipeline}}\cdot C_{\mathrm{outputSlot}})
\]

主场景为 Pool=4 Page、Residency=3 Page：
- Pipeline Depth=1：满深度最大输入驻留 3 Page。
- Pipeline Depth=2：满深度最大输入驻留 2 Page。

这不是固定缓存容量。真实 Selector 每次观察当前在途 Flight 数量：双槽 Pipeline 只有一个 Flight 时，可能暂时看到第三个可回收 Page；启动下一个 Flight 前，候选可行性检查必须计算新增输出槽并模拟回收。更新后的 Trace Model 按当前活动输出槽动态计算，而不是把 Depth=2 永远固定成两页缓存。

### 4.2 Ready Window=8 的结果

随机 Trace 使用固定种子 `20261207`。

| 工作负载 | Depth=1 FIFO | Depth=1 VABP | Depth=2 FIFO | Depth=2 VABP |
|---|---:|---:|---:|---:|
| Cyclic：A/B/C/D 循环 | 64 | 6 | 64 | 10 |
| Grouped：A×16、B×16、C×16、D×16 | 4 | 4 | 4 | 4 |
| Random4：固定种子的四页随机序列 | 14 | 5 | 31 | 9 |
| Unique：64 个不同 PageVersion | 64 | 64 | 64 | 64 |

### 4.3 Ready Window 敏感性

循环访问模式下：

| Ready Window | Depth=1（有效 3 Page） | Depth=2（有效 2 Page） |
|---:|---:|---:|
| 2 | 16 次上传 | 64 次上传 |
| 4 | 8 次上传 | 16 次上传 |
| 8 | 6 次上传 | 10 次上传 |
| 16 | 4 次上传 | 6 次上传 |

预分析结论：

1. Ready Window 必须足以暴露复用机会；Depth=2、Window=2 时，模型没有获得搬运收益。
2. Depth=2 因输出槽占用更多 Pool，输入驻留空间比 Depth=1 少一页。
3. 对已分组或完全唯一的数据，VABP 没有搬运收益。
4. 当四个热 Page 都能驻留时，FIFO 已经只需四次上传，VABP 不应再声称节省搬运。
5. 窗口扩大可能提高局部性，但会增加候选检查成本，不能只报告上传次数。

### 4.4 模型不能证明什么

该模型没有实际执行：
- DevicePool 的 best-fit 对齐分配和碎片行为；
- PageResidencyManager 的真实淘汰和异步状态；
- Page / Device Lease、CUDA Event 和 Pinned Staging；
- H2D / Compute / D2H 物理传输；
- Kernel 时间、Selection CPU 时间和端到端 Wall Time；
- 多输入 Page、不同 Page 大小、Workspace、Scratch。

因此模型中的上传次数只能用于挑选有区分度的实验 Trace，不得作为论文结果或 GPU 预测值。

## 5. 源码审查发现的问题与处理方案

以下问题必须在正式实验启动前逐项关闭，或由项目负责人明确接受其范围限制。

### G1 — ResourceObservation 候选检查的重复索引构造

**发现：** 原实现的 `ResourceObservation.obstruction()` 每检查一个候选 Tile，
都会从 `evictable_ranges` 重建 PageVersion → Allocation Range 字典；
调度窗口中有 W 个候选、R 个驻留 Page 时，会重复执行 O(W·R) 的索引构造。
此外，`available_versions` 原来每次访问都会重新做集合并集。

**已实施（R3.5-Prep-A）：**
1. `ResourceObservation.__post_init__` 每个 Observation 只构造一次
   `evictable_by_version`，并用只读 MappingProxyType 暴露。
2. `available_versions` 的 VALID ∪ fixed/UPLOADING 集合也按 Observation 缓存。
3. `obstruction()` 直接查询缓存索引，不再逐候选重建映射。
4. 新增测试验证索引和版本集合在多次候选检查中保持同一对象且不可修改。

**仍保留的成本：** 每个候选仍需复制当前可回收区间，并按 DevicePool 的 best-fit
对齐规则模拟输入、输出、Workspace 和 Scratch 的联合分配。这是候选间隔离的只读
模拟，避免候选 A 的试分配污染候选 B；其成本仍可能随碎片数增长，不能声称 G1
已经消除了所有 O(R) 工作。

**关闭条件：** 新增单测实际通过；与原实现的阻塞结果一致；CPU 微基准报告
64/512/2048/4096 个驻留 Page、不同 Ready Window 下的 Observation 与 Selection
耗时。若剩余区间模拟开销显著，再基于数据优化，不预先引入复杂数据结构。
### G2 — 当前 Ready Window 全阻塞时可能遗漏后续可执行 Tile

**发现：** Serial Tile Scheduler 原先只检查当前 Ready Window；Pipeline 在窗口全阻塞
时会先排空在途 Flight，但排空后仍只重试原窗口。窗口外可能存在资源需求更小、
当前即可执行的 Tile。

**已实施（R3.5-Prep-A）：**
1. 新增 `DeferredReadyWindow`，Serial 和双槽 Pipeline 共用。
2. 正常调度仍限制在 Ready Window；只有当前窗口全部被资源阻塞时才触发扫描。
3. Pipeline 优先排空能够释放资源的最旧 Flight，再重新观察原窗口；仍全部阻塞且
   没有在途 Flight 时，按 Ready Window 大小分块扫描 Deferred 与未来坐标。
4. Deferred Queue 只保存 Page 坐标；重新检查时通过 `plan.tile(coordinate)`
   重建轻量 Tile 描述，不长期保存完整 Tile Plan。活动 Tile 描述仍为 O(W)，
   但 Deferred 坐标队列最坏为 O(N)；这不是常数内存队列，必须通过
   `deferred_queue_peak` 记录峰值并报告其元数据成本。
5. 成功执行一个 Tile 后，后续调度优先重新检查 Deferred 坐标；如果完整扫描仍找不到
   可执行候选，才抛出 ResourceBudgetExceeded，不会无限循环。
6. Pipeline 的扫描源使用 `_tiles(plan, coordinates)`，因此 R4.1 的 Layer 坐标集合
   仍是硬边界，不能扫描到其他 Layer 的 Page。
7. 新增 Serial 与 Pipeline CPU 回归测试：前两个大 Page 被阻塞，第三个小 Page
   先执行；资源释放后再重新调度 Deferred Page。另覆盖全体阻塞时有限终止、
   R4 坐标子集不得越界，以及 Deferred Queue 高水位统计。

**关闭条件：** 两条执行路径的新增测试实际通过；无可行候选时完整扫描后有限终止；
坐标子集不越界；事务失败时所有已暂存输出回滚。
### G3 — Task Ready Window 只取排序后前 N 个任务及 Prefix 误判

**发现 A：** `LiveTaskScheduler` 原先只对排序后前 N 个 Ready Task 打分。
如果这些任务全部被阻塞，而后续 Ready Task 可执行，会错误报告 Task Window Blocked。

**发现 B：** `score_prefix()` 只检查 Task 的有限 Tile Prefix，但原来的
`TaskPrefixScore.blocked` 在 Prefix 全阻塞时就把整个 Task 判为 blocked。
对于一个有 100 个 Tile 的 Task，前 8 个被阻塞并不能证明第 9 个也不能执行。

**已实施（R3.5-Prep-A）：**
1. 初始 Task Window 仍按原顺序评分；只有整个初始窗口都被证明阻塞时，
   才继续按 Window 大小分块扫描后续 dependency-ready Task。
2. 所有扫描仍只从依赖已满足的 Ready 集合中选择，不越过 DAG 依赖。
3. `TaskWindowBlocked` 只在全部 dependency-ready Task 扫描后仍无可行任务时抛出，
   并保留 Task 扫描数、后缀 Tile 可行性扫描数和阻塞 Task ID。
4. `TaskPrefixScore` 新增 `complete`、`blocked_tile_count` 和
   `feasibility_scanned_tiles`。若初始 Prefix 中存在可执行 Tile，保留原有局部
   排名路径；若 Prefix 不完整且全部阻塞，则继续惰性扫描后缀，直到找到一个
   可执行 Tile，或证明整个 Task 全部阻塞。
5. 这样 Task 层不会把一个后缀实际也全部阻塞的 Task 错误选中、执行失败后
   中止整个批次；也不会把后缀存在可执行 Tile 的 Task 误判为 blocked。
   选中 Task 后，G2 Tile Scheduler 仍在真实执行时重新观察资源并选择坐标。
6. `LiveTaskChoice` / `LiveTaskReport` 记录 `feasibility_scanned_tiles`，使这项
   额外检查成本可见。
7. 新增测试覆盖窗口外可执行 Task、全体 Task 阻塞的有限终止、Prefix 后缀
   可执行/全阻塞两种情形，以及 DAG 依赖不被绕过。

**关闭条件：** 新增 CPU 测试实际通过；DAG 依赖和顺序 Commit 不变；
Task 顺序可复现；`scored_count`、`deferred_scan_count` 和
`feasibility_scanned_tiles` 正确反映扫描开销。
### G4 — Pipeline Depth 改变有效输入驻留容量

**发现：** 双槽 Pipeline 同时占用两个输出槽，不能沿用单槽模型的输入缓存容量。

**处理：**
- Runner 每次都根据 DevicePool、Residency、Pipeline Depth、每槽 Output / Workspace / Scratch 计算有效输入容量。
- 所有结果 JSON 保存上述参数。
- 比较 FIFO-PIPE2 与 VABP-PIPE2 时保持相同资源预算；不得把 Depth=1 的缓存容量套到 Depth=2。

**关闭条件：** 每个实验样本的有效输入容量可由配置重算；Runner 与预分析模型的假设一致。

### G5 — 现有 Residency 上传计数不是物理 DMA 时间线

**发现：** PageResidencyManager 在创建新 Replica 并提交异步 Copy 时增加 `upload_count` /
`upload_bytes`。成功执行后它可代表成功任务的 Replica Materialization 字节数，
但它本身不是 CUPTI 物理 DMA 时间线。

**处理：**
- 指标命名区分 `replica_upload_submissions` 与 `cupti_h2d_bytes`。
- 成功运行中核对两者；异常运行单独记录，不把已提交但失败的传输算成成功结果。
- 物理重叠和 DMA 字节必须由 CUPTI / Nsight Systems 确认。

**关闭条件：** JSON 不再把 Residency Counter 直接标成物理 DMA 完成字节。

### G6 — CUPTI Trace 不支持非对称 H2D / D2H 字节数

**发现：** 当前 `CuptiTrace.window(label, expected_bytes)` 要求 H2D 和 D2H 都等于同一个字节数。
局部复用场景可能 H2D 小于 D2H；多输入计算也可能 H2D 大于 D2H。

**处理：**
- 改为 `window(label, expected_h2d_bytes, expected_d2h_bytes)`。
- 可保留旧单参数兼容形式，但新 Runner 必须传两个独立期望值。
- Trace 必须校验 H2D、D2H、Kernel 记录数、Dropped CUPTI Records 和窗口边界。
- 将 CUPTI 输出与 Nsight Systems 至少做一次交叉核对。

**关闭条件：** 一组 H2D≠D2H 的合成 / 真实 Trace 能通过；错误字节数能明确失败。

### G7 — CUPTI Tracer 的平台和 ABI 限制

**发现：** 现有脚本明确针对 Windows x64 / CUDA Toolkit 12.6，并手工声明 CUPTI Activity 结构体前缀。

**处理：**
- 固定目标机器 Toolkit / Driver / CUPTI DLL 版本。
- 运行前核对结构体布局和 Activity Kind。
- 保留 Nsight Systems 作为独立交叉验证和失败时的备用证据。
- CUPTI 丢记录、结构解析失败或 H2D/D2H 字节校验失败时，该次 Trace 作废。

**关闭条件：** 当前 RTX 4060 环境完成一次 Trace 自检，并保留环境版本和原始 Trace。

### G8 — 现有旧性能基准不构成公平对照

**发现：** 历史 `effectiveness_rtx4060.json` 中，GMMR 的 Map 与 PyTorch 的 Sum 不是相同计算任务；历史数据版本为 GMMR 2.0.0，不能验证当前 R3.4 VABP。历史 `overlap_enabled=true` 也不是物理重叠证据。

**处理：**
- 旧数据仅保留为有界内存 / 大矩阵可运行的历史记录。
- R3.5 必须用相同输入、相同计算、相同输出检查和相同资源预算构建 FIFO 对照。
- 不能将旧版本的速度或 Pipeline 标志作为 R3.5 结果。

**关闭条件：** 所有正式结果带有当前 Git Commit、环境和对照模式。

### G9 — 当前 Adapter Tile 粒度是完整物理 Page

**发现：** Adapter 路径当前要求 `tile_shape == page_shape`。

**处理：**
- R3.5 的研究声明限定为 Page-granularity semantic Tile scheduling。
- 若未来需要任意逻辑 Tile，再单独设计 Page 内部 Tile、跨 Page 依赖和子页读写集。
- 不在 R3.5 性能实验中偷偷扩大研究范围。

**关闭条件：** 论文和报告明确写出 Page-granularity 限制。

### G10 — Task Scheduler 是顺序重排，不是 Task 并行

**发现：** VABPExecutor 持有 Runtime 执行锁，Task 按选定顺序执行并逐个 Commit。LiveTaskScheduler 当前只对全 Page 批次启用。

**处理：**
- Task 实验只比较 FIFO Task Order 与 Live Task Order。
- 每个 Task 内 Tile 策略固定，避免把 Task 和 Tile 两层收益混在一起。
- 不声称跨 Task 并发，也不声称混合 Map/Reduce/Page 的 Live Task Scheduling 已完成。

**关闭条件：** 实验和论文按“跨任务顺序调度”表述。

### G11 — Task Prefix Score 是局部排序信号，不是总流量预测

**发现：** `score_prefix` 只统计 Task 的有限 Tile Prefix，且基于声明顺序；
实际 Task 内 Tile Scheduler 可能再重排。

**处理：**
- 明确把该值标为 `prefix_missing_bytes_estimate`。
- 同时记录 Task 实际 H2D Replica Upload 字节。
- 若估计与实际偏差大，先分析 Prefix 代表性；不把 Prefix Score 当作全任务成本。

**关闭条件：** 结果 schema 和论文均不把 Prefix Score 称为实际传输量。

### G12 — Batch 不是 Batch-Atomic

**发现：** 每个 Page Task 有独立 Transaction；前面 Task 已 Commit 后，后续 Task 失败不会回滚前面的 Commit。

**处理：**
- Task 层性能实验使用独立 Destination，且每个样本运行在全新 Runtime。
- 故障测试分别验证 Task 级原子性与 Batch 已提交前缀语义。
- 不声称整批任务原子提交。

**关闭条件：** 故障报告记录已提交 Task、失败 Task 和回滚范围。

### G13 — Tile 重排必须由算子契约保证合法

**发现：** 资源调度器无法从 Python Kernel 中自动证明无副作用、输出完整初始化或跨 Tile 无数据依赖。

**处理：**
- PageOutputDecomposition 必须确定性描述每个输出 Page 的完整 ReadRegion。
- Kernel 必须无外部副作用，只能依赖声明的不可变输入和 Tile 元数据。
- 每个输出 Page 写集合不重叠且完整初始化。
- 不满足该契约的算法不允许进入 VABP 路径。

**关闭条件：** 文档、Adapter Conformance Test 和错误输入测试共同覆盖该契约。

## 6. 正式实验矩阵

正式实验必须在第 8 节所有准入项完成后才开始。

### E0 — 正确性与生命周期验收（不是性能实验）

在 RTX 4060 CUDA 主机运行：

```powershell
python -m unittest discover -s tests -p "test_live_pipeline_cuda.py" -v
```

必须验证：
- Serial 与 Pipeline-2 数值结果完全一致。
- 64 个 Page 的输出全部正确。
- 四个 Tile 复用同一输入 PageVersion 时只发生一次 Replica Upload。
- Scratch Arena 生命周期正确。
- Tile 2 故障发生在 Tile 0 已进入 Transaction Staging 之后，整个 Task 仍完整回滚。
- 无活跃 Lease、无 Deferred Release Allocation，Pool / Residency 账本一致。

这一步只证明正确性和生命周期，不证明物理重叠或速度提升。

### E1 — Tile 四模式局部性实验

四种模式必须通过同一事务 Harness，保持输入 Snapshot、输出 Descriptor、
PageOutputPlan、Kernel、Pool、Commit 边界一致：

| 模式 | 执行路径 | Tile 顺序 | Pipeline |
|---|---|---|---|
| FIFO-SERIAL | `execute_page_output_plan` | 声明顺序 | Depth 1 |
| VABP-SERIAL | `execute_live_page_plan` | Live 资源感知 | Depth 1 |
| FIFO-PIPE2 | `execute_page_output_pipeline`，不传 Selector | 声明顺序 | Depth 2 |
| VABP-PIPE2 | `execute_live_page_pipeline` | Live 资源感知 | Depth 2 |

不要通过默认 `VABPExecutor` 做 Tile-only 比较，否则可能同时启用 Task Scheduler。

**正向控制：**
- 4 MiB DevicePool。
- 1 MiB 输入 Page。
- 4 个源 PageVersion，64 个输出 Page。
- Cyclic Trace：A/B/C/D 循环。
- Ready Window=8。
- 每个 Tile 读取一个源 Page，完整复制到独立输出 Page。

**负向控制：**
1. Grouped Trace：输入访问已按 Page 分组。
2. Unique Trace：每个 Tile 读取不同 PageVersion。
3. Capacity-Fit：Pool=6 MiB、Residency=4 MiB，四个热 Page 均可驻留。

**窗口敏感性：** 主对照固定 Window=8；只有主对照完成后，再测 Window=2 和 16。
不在第一轮进行大规模参数扫描。

### E2 — 双槽 Pipeline 物理重叠实验

目的：隔离 Pipeline 本身是否产生物理重叠，不把局部性收益混入其中。

- 使用唯一输入 PageVersion，避免 VABP 局部性重排改变传输需求。
- 每个输出 Tile 读取两个输入 Page，写一个输出 Page。
- 使用固定的 Compute-intense Kernel（例如 512×512 float32 Page 的矩阵乘法，
  再加固定次数的逐元素后处理）。
- 固定输入、输出、Kernel 和 Pool。
- 主要比较 FIFO-SERIAL 与 FIFO-PIPE2；VABP-PIPE2 作为无复用开销对照。
- H2D 与 D2H 期望字节数分别计算，不能假设相同。
- CUPTI Trace 与同步 Wall Time 分开采集。

必须报告 H2D–Compute、D2H–Compute、三者同时重叠时间，而不是只报告 Stream 数量。

### E3 — 4 GiB / 1 GiB Pool 有界规模实验

目的：测量大矩阵下的调度开销、资源有界性和端到端表现。

- Logical Matrix：4 GiB float32。
- DevicePool：1 GiB。
- Page Shape：256×256，单 Page 256 KiB。
- Tile 数：16,384。
- 操作：确定性逐 Page Affine Transform。
- 输入 Snapshot 固定，输出一次 Commit。
- 四模式均运行。
- 该工作负载主要是 Unique / Low-reuse 控制，不应预期 VABP 减少 H2D。

历史 4 GiB 运行记录可作为规模参考，但必须在当前代码和当前环境重跑后才能成为 R3.5 证据。

### E4 — Task 层独立调度实验

只在 Tile 层结果可解释后运行。

- 构造 8 个相互独立的 Page Task。
- 每个 Task 写入独立 Destination。
- Source Snapshot 冻结，PageVersion 可跨 Task 复用。
- Task ID 的字典序与 FIFO 声明顺序一致。
- 构造交错访问的源 Footprint，例如 A/B/C/D/A/B/C/D。
- 每个 Task 内 Tile 策略和 Pipeline Depth 固定。
- 比较 `VABPExecutor(live_task_window=None)` 与
  `VABPExecutor(live_task_window=8)`。
- 增加无复用 Task DAG 作为负向控制。
- 记录 Task Order、Prefix Missing Bytes、实际上传字节、Eviction、每个 Task 的执行与 Commit 时间。

该实验只能支持“跨任务顺序调度”的结论。

## 7. 指标、Runner 和结果文件

### 7.1 必须记录的指标

| 类别 | 指标 |
|---|---|
| 正确性 | 全量输出校验、Commit Generation、失败回滚、Snapshot ID |
| 调度 | Tile / Task 选择顺序、Ready Window、候选数量、Selection Time、Deferred Queue Peak、Task Feasibility Suffix Scan Count |
| 估计 | Prefix Missing Bytes、Tile Missing Bytes |
| 实际物化 | PageResidency Replica Upload Count / Bytes、Cache Hit / Miss、Eviction |
| 物理 DMA | CUPTI H2D Bytes、D2H Bytes、传输时间线 |
| Pipeline | Depth、Backpressure Drain、Pinned Staging、Pipeline Pool Upper Bound |
| 资源 | DevicePool Peak、Residency Peak、Pinned Peak、Host RSS、CUDA Process Memory |
| 性能 | 同步 Execution Wall Time、Commit Time、总时间 |
| 环境 | Git SHA、Python、NumPy、PyTorch、CUDA、Driver、GPU、温度和频率 |

### 7.2 Runner 必须具备的功能

新增 Runner 不是另一个 Runtime，而是组合现有执行函数：

1. 四种 Tile 执行模式。
2. 每个 Sample 创建 Fresh Runtime 和 Cold DevicePool。
3. Matrix / Snapshot / Plan 准备时间与执行时间分开。
4. CUDA 执行边界前后同步。
5. Commit 时间单独记录。
6. 完整输出校验在计数器采样之后进行。
7. 每种模式保存独立 Raw Sample。
8. 自动输出 Median、IQR、Min、Max。
9. 保存实际配置、环境、Trace Pattern 和 Commit SHA。
10. 失败样本保留异常类型、失败 Tile、资源阻塞原因和清理状态。

### 7.3 结果文件结构

建议：

```text
benchmarks/
  preanalysis/
    vabp_trace_model.py
  vabp/
    runner.py
    workloads.py
    schema.py
    analyze.py
    configs/
      locality_positive.json
      locality_negative.json
      pipeline_overlap.json
      scale_4g_1g.json
      task_dag.json
    results/
      <commit>/<experiment>/<mode>/<sample>.json
    traces/
      <commit>/<experiment>/<mode>/<sample>.json
```

原始结果只追加，不覆盖；分析脚本从 Raw JSON 生成汇总表。

## 8. 正式实验准入门槛（Go / No-Go）

下面所有 P0 项完成前，不得启动正式性能实验。

### 8.1 设计冻结

- [ ] 研究范围和不声称的能力得到确认。
- [ ] H1–H6 假设、正反控制、结果决策表冻结。
- [ ] G1–G13 风险均有明确处理方式和负责人。
- [ ] 四模式执行路径确认，Task / Tile 两层隔离。
- [ ] 工作负载、Pool、Page、Ready Window、Kernel 固定。
- [ ] 结果 JSON Schema 固定。

### 8.2 代码与工具准备

- [ ] G1 每 Observation 一次索引/集合构造的回归测试通过；剩余 best-fit 区间模拟开销已量化。
- [x] G2 Serial 与 Pipeline DeferredReadyWindow 测试通过；全局无可行候选时有限终止，R4 坐标子集不越界。
- [x] G3 Task 窗口外扫描、全阻塞终止和 Prefix 不完整证明测试通过；DAG 依赖保持不变。
- [ ] G6 CUPTI Trace 支持非对称 H2D / D2H 期望字节。
- [ ] 四模式 Runner 已实现。
- [ ] Runner 的 CPU Backend 控制测试全部通过。
- [ ] 预分析模型脚本能生成可复现 JSON。
- [ ] 旧不等价 Baseline 不再被用作 VABP 对照。

#### R3.5-Prep-A G1–G3 targeted CPU regression commands

The complete pytest run reported 421 tests with 1 skipped and no failures;
this includes the committed Prep-A regression suite. The G1 best-fit/range-copy
microbenchmark remains a separate pending measurement.

```powershell
python -m unittest tests.planning.test_resource_availability.ResourceAvailabilityTests.test_evictable_version_index_is_built_once_and_read_only -v
python -m unittest tests.planning.test_resource_availability.ResourceAvailabilityTests.test_observation_copies_caller_supplied_indexes_before_freezing -v

python -m unittest tests.planning.test_live_pages.LivePageTests.test_scans_past_blocked_ready_window_and_retries_deferred_tiles -v
python -m unittest tests.planning.test_live_pages.LivePageTests.test_fully_blocked_plan_scans_all_tiles_then_fails_without_dispatch -v

python -m unittest tests.planning.test_live_pipeline.LivePipelineTests.test_pipeline_scans_past_blocked_window_and_retries_deferred_coordinates -v
python -m unittest tests.planning.test_live_pipeline.LivePipelineTests.test_coordinate_subset_scan_never_escapes_to_feasible_outside_page -v
python -m unittest tests.planning.test_live_pipeline.LivePipelineTests.test_scratch_admission_is_bound_to_exact_coordinate_subset -v

python -m unittest tests.planning.test_live_tasks -v
```

These targeted tests have been covered by the user's full local pytest run on
the Prep-A code baseline. The targeted unittest commands above remain available
for diagnosis, but the G1 CPU microbenchmark is not covered by that test result.

### 8.3 软件正确性验收

- [x] 当前分支完整 CPU Test Suite 通过：pytest 421 项，1 skipped。
- [x] Pyflakes / Compileall 通过。
- [x] Coverage 达到仓库门槛：88%。
- [x] MkDocs Strict Build 通过；设置 `NO_MKDOCS_2_WARNING=1` 后无项目 WARNING / ERROR，18 个设计页面均已纳入 nav。
- [x] Package Build / Twine Check 通过：生成 sdist 与 wheel，twine check PASSED。
- [x] 所有新增 CPU 回归测试包含在全量 pytest 验收中并通过。

### 8.4 目标 GPU 验收

- [ ] R3.4b 四个 CUDA 测试实际执行，不是 Skip。
- [ ] 数值、PageVersion 复用、Scratch、回滚全部通过。
- [ ] Lease / Event / Pool / Residency 账本一致。
- [ ] CUPTI 自检通过，H2D / D2H 非对称字节校验通过。
- [ ] 至少一次 Nsight Systems 交叉核对。
- [ ] GPU 温度、频率、外部进程和环境信息可以记录。

软件验收（8.3）现已通过；这不代表 8.2 的 G1 微基准、G6/G7、Runner 或 8.4 目标 GPU 验收通过。

**只有四组准入项全部勾选，才进入正式性能实验。**

## 9. 结果出现问题时的处理决策

| 结果 / 现象 | 首先检查 | 处理方向 | 是否继续性能实验 |
|---|---|---|---|
| CUDA 输出不一致 | Snapshot、ReadRegion、Kernel、PageVersion | 修正语义/版本绑定，重跑正确性 | 否 |
| 发生 Lease 泄漏或 Rollback 不完整 | Event、Deferred Release、Transaction Owner | 修复生命周期与回滚 | 否 |
| 正向控制实际 H2D 没下降 | Trace 是否有复用、有效驻留容量、Ready Window | 先验证负载是否真正制造局部性压力；再查 Observation | 否，先定位 |
| 估计 Missing Bytes 下降，Replica Upload 不下降 | available_versions、UPLOADING 复用、Eviction | 校准 Cost Model 和 Residency Observation | 否，先定位 |
| Replica Upload 下降，CUPTI H2D 不下降 | Counter 边界、Trace 丢记录、实际 DMA | 修复测量链，不能报告物理搬运收益 | 否 |
| H2D 下降，Wall Time 不变 | Selection Time、Compute 占比、关键路径 | 分别报告搬运收益和延迟；只在开销确实大时优化 | 可以完成诊断 |
| H2D 下降，Wall Time 变慢 | Observation / Obstruction CPU 开销 | 先减少重复扫描和索引构造，不增加新启发式 | 暂停扩大规模 |
| VABP 与 FIFO 一样 | 正向 Trace、有效容量、Ready Window | 确认实验有局部性机会；若仍无收益，收窄或否定调度假设 | 不扩大规模 |
| Grouped / Unique 也声称有大收益 | Counter 或对照污染 | 检查 Fresh Runtime、Cold Pool、Trace 生成和计数边界 | 否 |
| FIFO-PIPE2 比 FIFO-SERIAL 快，且 Timeline 有交叠 | Pipeline 独立收益 | 将收益归因于 Pipeline，不归因于 VABP | 是 |
| Pipeline Flag 为 True 但 Timeline 无交叠 | Stream / Event / CUPTI | 查找同步点、短 Kernel 或 Trace 问题 | 否，不能声称 overlap |
| Timeline 有交叠但 Wall Time 不降 | Compute/Transfer 比例、Launch 开销 | 报告物理交叠，不声称加速 | 可以完成诊断 |
| Tile 层无收益，Task 层有收益 | Task Footprint 与 Tile 局部性 | 将研究重点收敛到跨 Task 顺序调度 | 是，进入 E4 |
| Tile 和 Task 正向控制均无收益 | 真实复用机会和调度模型 | 重新评估 VABP 的核心贡献；必要时删除成本重排 | 停止扩展功能 |
| 当前窗口阻塞但窗口外可执行 | G2/G3 | 修复滚动扫描 / Deferred Queue | 否，先修复 |
| 只有 4 GiB 场景变慢 | 低复用下的选择开销 | 报告适用边界；不要为了唯一输入负载增加预测机制 | 可以完成诊断 |

## 10. 统计与可复现要求

- 每种模式先做一次独立 Warm-up，Warm-up 不计入样本。
- 局部性微基准至少 10 次有效 Sample；4 GiB 规模实验至少 5 次有效 Sample。
- 轮换模式执行顺序，降低 GPU 温度和频率顺序偏差。
- 报告 Median 与 IQR，不只报告最快值。
- 同一 Sample 的四种模式使用相同数据生成规则和资源配置，但每个模式使用全新 Runtime。
- 矩阵创建与 Snapshot 捕获放在计时区间外；Plan Preflight 是否纳入计时必须统一，并单独记录。
- 同步 Wall Time 与 CUPTI Profile 分开运行，不能把 Profiler 开销计入主性能结果。
- 每个结果保存原始 JSON、Trace、Git SHA 和完整环境。
- Trace 丢记录、输出校验失败、Lease 清理失败的 Sample 不得进入性能统计。

## 11. 创新点和论文证据边界

当前可以形成的候选贡献是：

1. **语义与物理 PageVersion 对齐：** 将算子声明的输出 Page 读依赖映射到不可变 PageVersion，而不是只用逻辑矩阵形状估计访问成本。
2. **Live Resource-Feasibility Filtering：** 使用真实 Lease、VALID/UPLOADING 副本、Pool 碎片和 Scratch Footprint 排除当前无法执行的候选。
3. **Hierarchical Ready-Window Ordering：** 在依赖合法的 Task 层和独立 Page Tile 层进行有界确定性重排。
4. **与 Transactional Async Page Pipeline 组合：** 不新建 allocator、Stream Manager 或 Commit Path，复用既有 Lease/Event/Transaction 生命周期。

这些是候选系统贡献，不自动等于已证明的性能创新。正式论文前仍需补充与已有 Cache-Aware Scheduling、GPU Dataflow Scheduling、
Out-of-Core Execution、Page Residency 管理工作的对比，证明差异不是简单的 LRU 重排或现有调度器的直接组合。

证据对应关系：

| 论文主张 | 必须具备的证据 |
|---|---|
| 语义正确的 PageVersion 执行 | Snapshot / Exact Output / Atomic Task Commit / Fault Rollback |
| Live Resource-Aware Tile Scheduling | 正向控制下真实 Replica Upload / H2D 下降，负向控制不虚报收益 |
| Cross-Task Scheduling | E4 独立 DAG 对照，Tile 策略保持不变 |
| Async Pipeline | CUDA 生命周期测试 + CUPTI/Nsight 物理时间线 |
| End-to-End Speedup | 同工作负载、同预算、重复同步 Wall Time 的统计改善 |

## 12. 执行阶段与交付物

| 阶段 | 工作 | 交付物 | 结束条件 |
|---|---|---|---|
| R3.5-Prep-A | 设计审查与 G1–G3 代码缺陷处理 | 本总文档、Prep-A Review、回归测试 | G1–G3 功能回归通过；G1 微基准单列待测 |
| R3.5-Prep-B | 模型、Profiler、Runner、Schema | Trace Model、Runner、CUPTI 更新、CPU 测试 | Runner 可在 CPU Backend 生成完整 JSON |
| R3.5-Prep-C | 软件验收 | 全套测试 / Coverage / Docs / Package 记录 | **已通过：421 tests / 1 skipped / 88% / strict docs / build + twine** |
| R3.5-Prep-D | 目标 GPU 正确性验收 | CUDA Acceptance Report | E0 全通过 |
| R3.5-Freeze | 固定配置、环境、Trace、统计和分析脚本 | Experiment Freeze Manifest | Go / No-Go 清单全通过 |
| R3.5-E1 | Tile 局部性四模式 | Raw JSON、上传统计、分析表 | 正反控制可解释 |
| R3.5-E2 | Pipeline 物理重叠 | CUPTI / Nsight Trace、Wall Time | 物理重叠与延迟分别可解释 |
| R3.5-E3 | 4 GiB / 1 GiB 规模实验 | Scale Report | 资源有界、输出正确、开销可量化 |
| R3.5-E4 | Task 层 DAG | Task Order / Transfer / Latency Report | Task 层收益独立可归因 |
| R3.6 | 研究贡献收敛与论文对比 | Contribution Matrix、Related Work、完整实验报告 | 每条主张都有对应证据 |

## 13. 当前下一步

R3.5-Prep-A 的 G1–G3 代码已提交，完整 pytest（421 项，1 skipped）通过，
Pyflakes、Compileall 与 88% Coverage 通过。G2/G3 功能回归已验证；G1 的
best-fit 区间模拟成本仍需单独做 CPU 微基准，因此不能宣称调度开销已全面优化。

R3.5-Prep-C 软件验收已完成：MkDocs 18 个设计页面已纳入 nav；设置
`NO_MKDOCS_2_WARNING=1` 后 `mkdocs build --strict` 无项目警告/错误；
`python -m build` 生成 sdist 与 wheel，`twine check` 通过。此次导航修复
提交为 `df65604dcdc040f8a70977e9a5ec1fc877d35fae`。

下一步顺序：
1. 进入 R3.5-Prep-B，先完成 G1 剩余区间模拟成本的 CPU 微基准与成本归因。
2. 完成 G6/G7：CUPTI 非对称 H2D/D2H 字节、自检、ABI 版本记录和 Nsight 交叉核对。
3. 实现并 CPU 验证四模式 Runner、Workload Generator 和 JSON Schema。
4. 在目标 CUDA 机器执行 R3.4b / R4.2 MemT 数值、版本、Scratch、回滚和生命周期验收。
5. 更新 MemT 验收依赖到最终通过软件验收的 GMMR 代码基线。
6. 完成 Experiment Freeze Manifest 与全部 Go / No-Go 后，才启动正式性能实验。

**当前正式性能实验状态：未启动。**

## 14. R4.1：MemT Native Head Page 接入 VABP

R4.1 将 GMMR 从独立矩阵管理/调度路径接入 MemT 的真实 Head Page 更新流程。
它是 R3 调度框架的下游 Adapter 验证，不替代 R3.5 通用四模式实验。

### 14.1 两仓库提交核验

| 仓库 | 分支 | 已核验提交 / HEAD | 说明 |
|---|---|---|---|
| GMMR | `research/r4-memt-vabp-r35` | `76a91f86d990af3dbdc1a35cea1f6e2a5ef3d3e9` | 坐标范围执行的最后文档提交；此前 4 个提交包含核心代码和回归测试 |
| MemT | `integration/gmmr-r4-vabp` | latest code/test commit `a1195f4bbc3593b7e9e41f6f86b7e943d3c85723` | 集成代码、测试及 checkpoint 指标已提交；后续分支提交仅更新验收文档 |
| MemT | 同上 | `9d13dca47134dd6a999473b250c5e78b7018d11e` | 扩展失败断言，覆盖 Published Slot、Manifest、Content Version 和 Layer State |

GMMR 的 R4 分支从 R3.5 的共同基点 `9667d33f` 分出；与最新 R3.5 分支
存在分叉，不能直接把旧 R4 分支当作最新主线。为避免丢失 R3.5 后续设计，
本分支 `research/r4.2-prep-a` 从最新 R3.5 HEAD 创建，并迁入 R4.1 的四个文件：
`page_output_pipeline.py`、`live_pages.py`、`tile_scratch.py`、
`test_live_pipeline.py`。

### 14.2 集成调用链

```text
GMMR Resource / PageVersion / Transaction
        ^
        | coordinate-scoped live Page pipeline
        |
MemT MemoryRuntime
  -> MemTMatrixAdapter
  -> execute_native_forward
  -> GMMRMemoryStep.write_native_heads
  -> stage_prepared_heads
  -> execute_live_page_pipeline(coordinates=current_layer_heads)
  -> two-slot Page pipeline
  -> one candidate Transaction
  -> one publication after all required Layers succeed
```

### 14.3 必须保持的正确性边界

1. GMMR MemoryObject 是整个 slot；MemT 一次处理一个 Layer。
   传给 GMMR 的 coordinates 必须只包含当前 Layer 的 Head Pages。
2. VABP 只能重排该坐标子集，不得跨 Layer 选择 Page。
3. Head 输出仍写回原始 Head 索引，调度顺序不能改变逻辑位置。
4. GDN-2 recurrence、projection、WY preparation 和 per-Head kernel 不因调度而重排。
5. 两个在途 Head 使用独立 TileScratch Arena；各自的 DeviceLease Event 保护释放。
6. 所有 Layer 的输出留在同一个候选 Transaction；所有 Layer 成功后才 Commit。
7. 第二个 Head 故障时，Published Slot、Manifest、Content Version 和各 Layer State
   必须保持不变。

### 14.4 三组 MemT 对照与证据边界

| 实验臂 | 执行方式 | 用途 |
|---|---|---|
| Resident | MemT 原有分页运行时 | 系统级参照 |
| GMMR-FIFO | GMMR 原生双槽 Pipeline，FIFO Head 顺序 | 隔离 Pipeline / GMMR 执行路径 |
| GMMR-VABP | 同一 GMMR 双槽 Pipeline，Live VABP Head 顺序 | 与 GMMR-FIFO 对照，隔离 VABP 调度收益 |

三组使用相同模型权重、输入和初始状态。主要检查 Residual、最终 Memory State、
Replica Upload/H2D 字节、上传次数、Eviction、DevicePool 峰值、延迟和失败回滚。

Resident vs GMMR-FIFO 是系统级比较，不能将差异全部归因于 VABP。
GMMR-FIFO vs GMMR-VABP 才是 VABP 的直接对照。

MemT Checkpoint Harness 是单次正确性和 Counter Probe；它不能替代 R3.5
的统计 Runner，也不能证明 CUPTI 物理重叠。R3.5 的四模式通用实验和 R4 的
MemT 三臂实验必须分别报告。

### 14.5 当前验收状态

- [x] 两仓库分支与指定提交存在。
- [x] GMMR 坐标约束代码与 CPU 回归测试已提交。
- [x] MemT 原生 Adapter、Head Plan、Native Step 和 Checkpoint Harness 已提交。
- [x] MemT 故障测试已增加 Manifest / Content Version 断言。
- [ ] GMMR 坐标回归测试实际运行通过。
- [ ] MemT CPU 集成与选项校验实际运行通过。
- [ ] 真实 Qwen MemT CUDA Checkpoint 实际运行通过。
- [ ] Residual / Final State 数值等价通过。
- [ ] VABP 在受控 warm-residency 条件下减少实际 H2D。
- [ ] 物理 Pipeline overlap 与端到端性能得到独立测量。

测试命令和 Checkpoint 参数见 MemT 的
`inference/MATRIX_MEMORY_R4_VABP_MEMT_VALIDATION.md`。执行前必须把该文档的 GMMR
依赖指向统一分支的具体 Commit SHA，而不是旧 R4 分支。

**当前状态：R4.1 代码已落地；CPU/CUDA 验收均不能标记为通过。**
