# U4.7：跨事务双槽 GPU 执行器设计

状态：设计基线；现有 NativeGroupExecutor 已具备跨事务分波执行与 CUDA Stream / Graph 路径，但显式 Slot 状态机、逐 Lane Fence 释放和时间线验收仍需补齐。  
代码基线：`integration/v3.4-unified`。  
前置阶段：U4.5 VABP 双槽联合调度、U4.6 Reader Lease / Resident Reader Set。

## 1. 目标与边界

U4.7 不另造调度器、显存池或事务提交协议。它把已有 `GrantGroup + NativeGroupExecutor + NativeWindowAuthority + PhysicalLedger` 收敛为可观测、可验证的双槽执行模型。

目标：

1. 最多两个独立事务 Lane 可同时处于执行窗口内；每 Lane 的 Slot 数由已授权窗口数限制。
2. 每个 Slot 独立跟踪输入搬运、Kernel 提交、输出搬运和 Fence，不以 Python 列表成员关系推断 GPU 生命周期。
3. 每个 Lane 的 Reader Lease 覆盖该 Lane 对 Resident 的全部 GPU 读取；Lane 的全部 Slot Fence 确认后才释放该 Lane Lease。
4. Lane A 完成后可以独立提交/结算，不得释放 Lane B 的 Lease、窗口或候选输出。
5. 任何 Slot 的执行状态不确定，都必须进入 UNKNOWN / quarantine；不得以另一 Slot 或另一 Lane 的成功 Fence 推断其安全。
6. 保留每个事务独立的 Candidate、Rollback、Manifest 发布和 Commit 边界。

非目标：

- 不改变矩阵更新数学语义、PageVersion 或 Snapshot 语义。
- 不替代 DRR / GrantGroup 的租户公平选择。
- 不把 CPU 线程并行称为 GPU overlap。
- 不声称已有双槽实现已通过真实 GPU 时间线验收。
- 不在本阶段引入多用户公平策略或新的缓存淘汰策略。

## 2. 当前实现与缺口

当前实现已经具备以下基础：

- `StateCoordinator.choose_group` 最多选择两个独立事务。
- `GrantGroup` 为每个 Lane 创建独立 ServiceLedger、Grant 和 Reader Lease；Resident 输入可共享，Window / Candidate 仍独占。
- `prepare_native_group` 联合准备资源并原子授权。
- `stage_native_group` 对每 Lane 维护 staged / inflight 队列，使用多个 Window；CUDA 路径为 Lane 创建 Stream，并可为 Graph Window 绑定独立 Stream。
- 每 Lane 的 `NativeWindowAuthority.finish` 检查未完成 Window，逐个执行 Fence 后调用 GrantGroup finish。
- U4.6 的 Reader Lease 只有在 Lane finish 确认 Fence 后才释放。

仍需补齐：

1. Slot 生命周期目前隐含在 `staged`、`inflight`、Window 字段和 Graph pending 对象中，缺少统一状态对象与非法迁移检查。
2. 当前组执行在全部 Lane 的 Stream 同步后再逐 Lane finish，安全但偏保守；尚未形成 Lane A Fence 后独立释放、Lane B 继续运行的端到端执行证据。
3. Slot 的 H2D / Compute / D2H Event 依赖尚未统一投影为可审计记录；Host enqueue 时间不能代替设备执行时间。
4. UNKNOWN 的粒度需要明确：某 Lane 发生不确定完成时，必须隔离该 Lane 的资源；若共享底层状态或账本约束无法证明另一 Lane 可安全继续，则保守升级为整个 Group UNKNOWN。
5. 缺少 Nsight Systems / CUDA Event 的可复现实验协议，尚不能宣称双槽产生了真实重叠或性能收益。

## 3. 执行对象模型

### 3.1 Lane

Lane 对应一个独立矩阵事务，拥有：

- Operation / Grant；
- 独立 ServiceLedger 事件表；
- 独立事务 Snapshot、UpdateAdmission、Candidate Outputs；
- 独立 Reader Lease 集合；
- 一个或多个 Slot；
- 独立的 Fence、Finish、Retire、Settle 和 Commit 结果。

共享资源仅限明确授权的不可变 Resident 输入和协调器级物理账本。事务写集、输出候选、窗口、发布状态不得跨 Lane 混用。

### 3.2 Slot

每个 Slot 是一个已授权的物理执行窗口，绑定唯一 Lane 和唯一 Window。建议显式记录：

- `slot_id`、`lane_id`、`window_id`；
- 输入 PageVersion 集合和对应 Reader Lease；
- H2D、Compute、D2H Stream / Event；
- 当前 Candidate / Tile；
- 设备端 pending Event；
- 已确认的 Host Fence 证据；
- 失败原因与最后一次合法状态。

Slot 状态机：

`IDLE → PREPARING → INPUT_PENDING → INPUT_READY → COMPUTE_PENDING → COMPUTE_READY → OUTPUT_PENDING → FENCED → RECLAIMED`

允许在没有 H2D 的 Resident Hit 路径中从 `PREPARING` 进入 `COMPUTE_PENDING`。无输出搬运的路径可从 `COMPUTE_READY` 进入 `FENCED`。

任何设备 Event 查询失败、Stream 同步失败、设备上下文错误或资源所有权账本冲突，都进入 `UNKNOWN`，不得继续复用 Slot。

### 3.3 Lane 状态机

`SELECTED → PREPARED → AUTHORIZED → RUNNING → DRAINING → FENCED → RETIRING → SETTLED`

- Lane 进入 RUNNING 前，全部必需 Slot、窗口、Resident Lease 和 Candidate 资源必须完成授权。
- Lane 只有在所有 Slot 都进入 FENCED / RECLAIMED 后，才允许调用 `GrantGroup.finish`。
- Lane 只有在其窗口与输出候选完成独立退休后，才允许 `settle`。
- 任一 Slot UNKNOWN 时，Lane 进入 UNKNOWN；不得释放 Reader Lease 或回收可能仍被 GPU 使用的资源。

## 4. 双槽推进协议

对每个 Lane 使用有界 Slot Ring，默认深度 2；实际深度不得超过已授权 Window 数和预留的 Host / Pinned / HBM 容量。

每轮推进：

1. 为空闲 Slot 选择下一个 Ready Tile。
2. 确认输入 PageVersion 属于该 Lane 授权的版本集合；冷输入先准备 H2D，Resident Hit 不重复上传。
3. 在明确的 Stream 依赖下提交 H2D / Compute / D2H。
4. 记录各阶段 Event 与 Slot 状态，不因 Kernel 已 enqueue 就把 Slot 标为完成。
5. 轮询或等待最早可回收 Slot；Host Fence 成功后确认实际工作量、写回完整输出并释放 Slot 级临时资源。
6. 该 Lane 所有 Slot 均 Fence 后，执行 Lane finish；另一 Lane 可继续运行。
7. 每 Lane 独立 Retire / Settle；矩阵 Commit 仍由各自 Transaction 调用，不由 Group Executor 合并。

同一 Lane 的两个 Slot 可以流水推进；不同 Lane 可以交错推进。跨 Lane Graph 合批是可选优化，不得改变 Slot 的独立 Fence 与所有权边界。

## 5. Reader Lease 与 Resident 共享规则

- 一个 Lane 对每个 Resident Claim 获取独立 Reader Lease；不同 Lane 可同时读取同一不可变 Resident。
- Slot 绑定的 Resident 输入必须属于该 Lane 已授权的 Reader Lease 集合。
- Slot Fence 只证明该 Slot 的 GPU 工作完成，不直接释放 Lane Reader Lease。
- Lane 全部 Slot Fence 后才释放该 Lane 的 Reader Lease。
- Lane A 释放后，只能减少 Resident Reader Set 中 A 的 Lease；Lane B 的 Lease 必须保持 ACTIVE。
- Reader Lease UNKNOWN 时，Resident Claim 进入 quarantine；禁止普通回收、重新绑定或以其他 Lane 的成功完成来解除隔离。
- 共享 Resident 不允许跨租户、跨 Worker Epoch 或跨版本读取；版本身份必须由授权适配层复核。

## 6. 错误处理与回滚

| 故障点 | 处理 |
|---|---|
| Slot 预留失败且未提交 GPU 工作 | 释放该 Slot 已确认未使用的准备资源；保留其他 Slot / Lane 的正确所有权 |
| H2D / Compute / D2H enqueue 失败，设备状态可确认 | 对该 Slot 做有证据的 drain / fence，再执行局部清理 |
| Event / Stream 同步失败或完成状态未知 | Slot、Lane 对应 Reader Lease 和物理资源进入 UNKNOWN / quarantine |
| Lane A 已 Fence，Lane B 仍运行 | A 可独立 Finish / Retire / Settle；不得触碰 B 的资源 |
| Lane A 失败，Lane B 设备工作仍可确认 | 只回滚 A；B 继续到自己的 Fence 和事务边界 |
| 无法证明失败 Lane 与 Peer Lane 的设备资源完全隔离 | 整个 Group UNKNOWN；禁止 Peer 退款或资源回收 |
| Candidate 输出写回失败 | 不发布该 Candidate；沿事务原有 rollback 路径清理 |
| 单个事务 Commit 失败 | 只回滚该事务；另一个事务的 Commit / Snapshot 不受影响 |
| Group bookkeeping 失败 | 保留可追踪责任；不得伪报 Slot / Lease 已释放 |

## 7. 必须完成的实现任务

### U4.7-A：显式 Slot 状态对象

新增内部 Slot 数据结构与受控状态迁移；把当前 staged / inflight 的隐式状态逐步迁移到 Slot 对象。先保持调度顺序与执行路径不变，作为纯结构化重构。

### U4.7-A 实现记录（首轮）

当前已新增 `native_execution_slot.py`，定义 `NativeExecutionSlot` 与受控状态迁移，并由 `NativeGroupExecutor` 为每个已授权 Window 建立对应 Slot 记录。现有 `staged / inflight` 队列暂时保留，作为调度兼容层；Slot 对象开始承担生命周期校验，不改变候选选择、提交顺序或事务边界。

当前投影规则：

- 预取前进入 PREPARING，完成预取调用后进入 INPUT_PENDING。
- Window 激活 / Graph batch 提交成功后，进入 INPUT_READY、COMPUTE_PENDING。
- `ProtectedWindow.finish` 返回并完成工作量确认后，进入 COMPUTE_READY、FENCED、RECLAIMED。
- 当前 `ProtectedWindow.finish` 将计算完成、输出处理和 Fence 收敛在同一接口中，因此首轮实现不会伪造一个可观测的 OUTPUT_PENDING 区间；该阶段将在 U4.7-B 拆分 Event 后接入。
- 提交异常时 Slot 进入 UNKNOWN，禁止复用；UNKNOWN 是终态。

新增 CPU 状态契约测试覆盖合法迁移、非法跳转、Slot 复用和 UNKNOWN 终态。**代码已接入，测试尚待 CI / 本地执行；本记录不代表单测或真实 CUDA 验收通过。**

### U4.7-B：逐 Slot Fence 记录

为 H2D / Compute / D2H 建立明确 Event 依赖与 Fence Receipt。Receipt 至少关联 Lane、Slot、Tile、Stream / Event 身份和完成状态；禁止以 host enqueue 时间作为完成证明。

### U4.7-B 实现记录（首轮）

新增 Slot 级 Event / Fence Receipt：

- 普通异步搬运路径：在 H2D Stream、Compute Stream、D2H Stream 分别记录 CUDA Event；Receipt 按依赖顺序同步这些事件。
- 显式 Graph Pipeline 路径：复用实际 H2D Event、Kernel 完成 Event、D2H 完成 Event，并记录各自真实 Stream 身份。
- 捕获式 Graph / Batch Graph 路径：使用 Graph Replay 返回的完成 Event 作为该 Slot 的 `graph_completion` 证据，不伪造图内部不可单独观测的 H2D / Compute / D2H 边界。
- Receipt 绑定 Lane、Slot、Tile 和事件/Stream 身份；Event 同步失败时 Slot 进入 UNKNOWN，保留资源，不继续回收。
- `finish_oldest` 先同步 Slot Receipt，再执行原有 Window 输出收集与账本确认；原事务提交边界保持不变。

为取得显式 Pipeline 的真实 Compute Event，PageGraphArena 现在保留 Kernel 完成 Event 及 Compute / D2H Stream 身份，ProtectedWindow 将其投影到 Slot Receipt。

新增 CPU 测试覆盖 Receipt 的事件顺序、失败传播和仅在确认回收后清除 Event 引用。**代码已接入；CI / 本地测试和真实 CUDA 验收尚未确认。** Graph Batch 当前只提供整体 Replay 完成 Event，不宣称已具备捕获图内部各阶段的独立时间戳；后续 U7 Timeline 会以 Nsight Systems 原始证据验证实际阶段关系。

### U4.7-C：逐 Lane 独立 Drain / Finish

允许 Lane A 在自身全部 Slot Fence 后独立 finish / retire / settle，而 Lane B 继续执行。共享 Resident 的 Reader Lease 按 Lane 独立释放。

### U4.7-C 实现记录（首轮）

执行器现在为每条 Lane 维护独立的完成标记。每轮 Slot 推进和跨 Lane 合批之后，分别检查该 Lane 是否已耗尽候选、没有 staged 工作、没有 inflight Slot，且该 Lane 的所有 Slot 均已 RECLAIMED。满足条件后立即执行：

1. `NativeWindowAuthority.finish()`：确认本 Lane Window Fence，并调用 GrantGroup 的 Lane 级 finish，释放本 Lane Reader Lease。
2. `NativeWindowAuthority.retire()`：回收本 Lane 独占 Window / Candidate 资源，结算本 Lane ServiceLedger，并从 GrantGroup 移除该 Lane。
3. Peer Lane 的 Grant、Reader Lease、Window、Candidate 和 ServiceLedger 保持不变；GrantGroup 仅在最后一条 Lane settle 后关闭。

删除了执行器末尾对所有 Graph Stream 的全局同步屏障。CUDA 完成证据由 U4.7-B 的 Slot Receipt 提供；Lane finish 再执行自身 Window Fence。执行器在离开准备上下文前检查所有 Lane 已独立 settle、所有 Slot 已回收。

新增非对称 CPU 集成回归：Lane A 只更新一个 Tile，Lane B 更新三个 Tile；在 Lane B 执行最后一个 Tile 时，断言 Lane A 已完成 `_done`、已从 Group Lane 表移除，而 Group 和 Lane B 仍处于活动状态。随后分别提交两笔事务并核对矩阵结果。

**实现与测试代码已提交，尚未实际执行测试；CI 当前 queued。** 本阶段只实现成功路径的独立 Drain / Finish / Retire / Settle。设备状态未知或跨 Lane 资源隔离无法证明时，现有策略仍保守升级整个 Group UNKNOWN；局部失败隔离和故障矩阵属于 U4.7-D。

### U4.7-D：UNKNOWN 隔离与故障矩阵

注入 H2D、Kernel、D2H、Event 查询、Stream 同步、Lane cleanup 和第二 Lane 故障；逐项验证隔离边界、Reader Lease、Candidate、Window、事务回滚和账本状态。

### U4.7-D 实现记录（首轮）

本轮收紧执行器的异常出口：只要任一 Lane 已进入 started / retiring，执行器发生任何未被证明可局部恢复的异常，就从仍处于 started / retiring 的 Grant 调用 `GrantGroup.unknown()`。GrantGroup 将所有尚存 Lane 标记为 UNKNOWN，冻结协调器，并将 Reader Lease 与非 Resident 独占 Claim 隔离。不会因为某个 Peer Lane 已经成功 Fence / settle，就推断失败 Lane 的设备工作已停止。

新增失败回归断言：Kernel 注入失败后，协调器冻结、Group 中所有仍存 Lane 均为 UNKNOWN，HBM / pinned 资源进入 quarantine；事务回滚不得发布部分矩阵。

**边界说明：** 当前实现刻意采用 Group 级保守隔离，而非声称支持 Lane 级局部故障恢复。独立成功收尾（U4.7-C）与失败时的全组隔离并不矛盾：已 settle 的 Lane 已从 Group 移除，其账本结算不会被撤销；仍存 Peer Lane 则被隔离。若未来要在 Peer Lane 继续运行的同时恢复单 Lane，必须先证明其 Stream、Resident Reader、Candidate、Pinned staging 和共享物理账本完全隔离，并增加真实 CUDA 故障注入证据。

代码与断言已提交；尚未执行本地测试，CI / 真实 CUDA 验收待完成。

### U4.7-E 实验入口（首轮）

新增 `scripts/bench/u47_cuda_replay.sh`，直接调用生产 `NativeGroupExecutor` 集成测试，而不是只运行独立的合成 memcpy/kernel microbenchmark：

- CUDA 参数矩阵覆盖 FIFO / VABP / VE-VABP、成功 / Kernel 故障、冷输入 / Resident warm 输入。
- 成功路径检查双事务结果、`max_pending == 2`、实际传输字节、Resident Hit、Candidate 和独立 Commit。
- 故障路径检查 Group UNKNOWN、物理资源 quarantine 和事务回滚。
- 随后用 Nsight Systems 对双事务 FIFO 成功路径采集 CUDA API、Memcpy、Kernel、NVTX 和 Graph Node 时间线，并导出 SQLite。

在具备 CUDA、PyTorch、pytest、Nsight Systems 的目标 GPU 主机执行：

```bash
bash scripts/bench/u47_cuda_replay.sh
```

输出默认写入 `artifacts/u47-cuda-replay/`，可通过 `U47_OUT_DIR` 指定目录。脚本在 CUDA 不可用或缺少 nsys 时立即退出，避免把 CPU 回放误报为 GPU 证据。

**当前状态：实验入口已提交，尚未在目标 GPU 主机执行。** 测试脚本通过只证明集成路径可运行；Nsight 时间线必须进一步人工/脚本检查两个 Lane 的 kernel、H2D、D2H 区间和 stream 依赖，确认真实 overlap 后才能报告 U4.7-E 通过。SQLite 导出本身不等于 overlap 已成立。

### U4.7-E：真实 CUDA 时间线验收

用 CUDA Event 和 Nsight Systems 采集 H2D / Compute / D2H 时间线，确认：
- 同一 Lane 的两个 Slot 确实存在合法流水；
- 两个 Lane 的独立工作可交错；
- Event 依赖没有读写竞争；
- Fence 前 Reader Lease 与 Buffer 不会释放；
- HBM / Pinned / Host 峰值不超过预算；
- 失败后无悬挂 Lease、Allocation 或错误发布。

性能收益必须以端到端耗时、实际传输字节、设备 Event 时间、峰值内存和回滚成本共同衡量；仅有多 Stream 或多个 Graph 不构成 overlap 证据。

## 8. 验收门槛与停止条件

- A/B/C/D 的 CPU 状态机与故障注入测试通过。
- CUDA 集成测试通过，覆盖两个 Slot、两个 Lane、共享 Resident、独立 Fence 和 UNKNOWN。
- 真实 GPU Runner 完成 U4.7-E；没有 GPU Runner 时只能报告“实现完成 / CUDA 待验收”。
- Nsight Systems 时间线证明存在预期的设备端重叠后，才可宣称双槽 overlap 成立。
- 每个事务的矩阵结果与串行基线逐元素一致；事务失败不影响 Peer Lane 的正确发布。
- 所有 Reader Lease、Slot、Window、Pinned staging 和 Candidate 最终状态可审计；UNKNOWN 必须显式保留，不能通过普通清理路径消失。

U4.7 通过后，执行器的正确性、所有权与设备时间线才形成闭环；之后进入 U5 在线 HTTP 验收、U6 受限 HBM 性能实验和 U7 CUDA Timeline 分析。
