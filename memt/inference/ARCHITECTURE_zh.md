# MemT 运行时架构总览

本文面向第一次接手 `src/memt_stack/inference/runtime` 的工程师，回答三个问题：

1. 这套代码在 SGLang 里扮演什么角色；
2. 60 多个模块分别负责什么、为什么这样分层；
3. 要改一个功能时应该从哪个文件开始。

先读 [README_zh.md](README_zh.md) 了解启动参数、HTTP 接口和客户端用法。本文说明当前代码结构；§7 记录通用矩阵记忆管理的设计与实施现状。`runtime/matrix/` 已实现通用核心（Contract / Page / Segment / Transaction）与 MemT 适配，A/B/C 三类矩阵共用同一管理核心；MemT paged-contract 路径已由通用核心管理逻辑页和候选事务，流式执行仍待完成（见 §7 实现现状）。

---

## 1. 一句话定位

MemT 在 SGLang 的普通 KV cache 之外，为每个会话维护一份**可保存、可恢复、可事务提交的潜在记忆状态**。运行时负责：

- 把逻辑记忆状态映射到固定的 GPU/Host 物理槽位；
- 在一次模型前向中完成该批会话的记忆读写；
- 用会话租约、事务和提交回执保证并发安全；
- 在多 rank 部署中让持有同一会话的进程对“状态身份”达成一致；
- 把记忆导出为 safetensors 快照，并在需要时恢复。

---

## 2. 运行形态

```text
Python 客户端 / HTTP 调用方
        │  /memt/control、带 MemT RID 的 /generate
        ▼
┌──────────────────────────── tokenizer 侧 ────────────────────────────┐
│ server/http.py        安装路由与中间件                                │
│ server/admission.py   调度前校验；工作进程确认后才回执                │
│ server/service.py     会话、租约、epoch、事务编排（不持有张量）       │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ server/control.py：SGLang 类型化控制通道
                                │ 携带版本化 JSON envelope
                                ▼
┌──────────────────────────── 每个 worker ─────────────────────────────┐
│ server/factory.py     按配置创建 GPU/Host 池并装配运行时              │
│ execution/executor.py 逐层执行记忆读写，推进提交进度                  │
│ session/*             会话、事务、回执、逐次前向计划                  │
│ residency/*           整次前向的 GPU 准入、pin 与 LRU 换入换出        │
│ state/*               逻辑状态与 GPU/Host 物理表示、拷贝、快照        │
│ rank/*                注意力 TP 组内的协商、发布与恢复校验            │
└──────────────────────────────────────────────────────────────────────┘
```

要点：

- **tokenizer 侧不持有记忆张量**，只保存会话元数据、租约和事务进度。
- 所有物理操作都发生在 worker 侧，并且必须在**前向流围栏**之后执行。
- `server/hooks.py` 是唯一把 MemT 接入 SGLang 分配器、调度器和 tokenizer 的适配层；其余模块不感知 SGLang 内部对象。

---

## 3. 目录地图

```text
memt_stack.inference/
├── launch.py                 启动入口、参数校验、模型识别
├── validation.py             不支持的 SGLang 执行模式与环境校验
├── protocol/                 前后端共享的线格式、RID、错误类型
├── client/                   Python 客户端（对话、记忆、多用户）
├── models/                   各模型适配器与层内记忆读写实现
│   ├── common/               共用配置、权重、打包与钩子
│   ├── registry/             SGLang 外部模型注册入口（EntryClass）
│   ├── qwen/                 Nano（Qwen3.5 MoE）
│   ├── qwen2/                单卡 Qwen2 适配
│   ├── qwen35/               单卡 Qwen3.5 稠密适配
│   ├── deepseek/             Flash
│   └── nemotron/             Pro
└── runtime/
    ├── __init__.py           仅声明分层；导入不加载 SGLang
    ├── config.py             部署容量、控制超时、请求大小限制
    ├── features.py           实验开关及其组合校验
    ├── state/                逻辑状态 + 物理表示（最底层，也是通用矩阵的资源后端）
    ├── matrix/               通用矩阵记忆管理核心（Contract / Page / Segment / Transaction）
    ├── residency/            GPU 驻留准入与换入换出
    ├── rank/                 跨进程一致性协商
    ├── session/              会话、事务、逐次前向计划、原生 KV 配对
    ├── execution/            模型前向执行与 CUDA Graph 实验
    └── server/               HTTP、控制通道、SGLang 钩子、worker 装配
```

`models/registry/` 是 SGLang 外部模型注册面：`launch.py` 把
`SGLANG_EXTERNAL_MODEL_PACKAGE` 指向该包，SGLang 扫描其中的 `EntryClass`。
新增模型家族时在此增加一个注册模块，而不是改动模型实现目录。

测试目录与被测子包一一对应：

```text
tests/
├── fixtures/                 跨用例共享的池、Host 与传输夹具
├── state/ residency/ rank/   与 runtime 子包对应
├── matrix/                   通用矩阵核心单测（A/B/C、页表桥接）
├── session/ execution/
├── models/ client/ runtime/  与 models、client 和 runtime 根模块对应
└── integration/              需要 CUDA / 多进程的真实回归入口
```

依赖方向（箭头表示“可以导入”）：

```text
state  →  residency  →  session  →  execution  →  server
                    ↘        ↓           ↑
                      rank ──┴───────────┘   （横向协商，可被上述各层调用）

config.py / features.py：跨层共享，任何层都可导入。
```

硬性规则：

- **低层不得导入高层**。`state` 不知道 `residency` 的存在，`residency` 不知道 HTTP。
- `rank` 只做协商，不存储状态，也不执行模型。
- `server` 是最外层适配层，允许导入所有下层。
- `state/types.py`、`state/versions.py`、`state/geometry.py`、`state/transitions.py` 是纯元数据模块，**不得导入 torch**；`state/__init__.py` 因此使用惰性导出。

### 3.1 `state/`：逻辑状态与物理表示

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `types.py` | 逻辑身份与 GPU/Host 租约类型 | `StateHandle`、`StateRecord`、`PhysicalSlotLease` |
| `versions.py` | 纯元数据不变量、最新副本判定 | `require_idle`、`residency_status` |
| `geometry.py` | 不可变层形状与 FP32 容量核算 | `StateGeometry`、`state_bytes_per_session` |
| `errors.py` | 状态 IO 错误跨控制通道传播 | `raise_storage_error` |
| `slots.py` | 固定容量槽位分配与代际校验 | `SlotAllocator` |
| `slot_guards.py` | 槽位的独占转移所有权 | `SlotGuards` |
| `device.py` | 固定 FP32 GPU 张量池 | `StatePool` |
| `page_pool.py` | FP32 head 页的 slab 分配与独立物理租约 | `PagePool`、`PageLease` |
| `paged.py` | 当前 MemT 整段到 head 页映射与 GPU 地址表 | `PagedStatePool` |
| `host.py` | pageable Host 张量池 + 有界锁页 staging | `HostStatePool` |
| `host_budget.py` | Host 容量上限、staging 窗口与分配预检 | `HostPoolConfig`、`preflight_host_pool` |
| `capacity.py` | 启动前静态容量规划与校验 | `plan_capacity`、`CapacityReport` |
| `staging.py` | 经由有界锁页窗口的分块 H2D/D2H | `copy_through_staging` |
| `host_transitions.py` | Host 管理写入的独立令牌与确认规则 | `begin_host_write` |
| `copy.py` | 同步 FP32 bundle 拷贝（pageable 侧过 staging） | `copy_device_to_host`、`copy_host_to_host` |
| `copy_validation.py` | 同步/异步拷贝共用的参数校验 | `validate_copy` |
| `transitions.py` | 纯写入/传输状态转移 | `begin_write`、`complete_write`、`fail_write` |
| `transfer.py` | worker 内异步 H2D/D2H 引擎 | `StateTransferEngine` |
| `transfer_completion.py` | CUDA 完成确认与版本发布 | `_record_event` |
| `transfer_ticket.py` | 传输回执，持有元数据与张量所有者 | `TransferTicket`、`TransferStatus` |
| `storage.py` | 池选择、分配、完整逻辑状态克隆、候选写目标 | `StateStorage` |
| `reclamation.py` | 可重试的物理清理 | `StateReclaimer` |
| `registry.py` | 权威元数据与转移门禁 | `StateRegistry`、`state_locked` |
| `snapshot.py` | 逻辑状态与快照格式的适配 | `export_state`、`import_state` |
| `safetensors.py` | memory-only safetensors v1 文件格式 | `save_snapshot`、`load_snapshot` |

### 3.2 `residency/`：GPU 驻留

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `manager.py` | 整次前向准入、等待、释放与 drain | `MemoryResidencyManager` |
| `pins.py` | 执行 pin，GPU 完成确认前不释放 | `ResidencyPins` |
| `policy.py` | 仅在“可安全驱逐”集合上做确定性 LRU | `lru_candidates` |
| `migration.py` | Host↔Device 加载与回写 | `ResidencyMigration` |
| `types.py` | 不可变准入请求与物理绑定 | `ResidencyRequest`、`ResidencyLease` |
| `events.py` | 在前向执行流上记录完成事件 | `record_completion` |
| `config.py` | Host 驻留容量与支持的部署范围 | `gpu_slot_capacity`、`validate_residency_config` |

`residency` 只决定“哪些状态此刻在 GPU 上”。逻辑状态永远不会因为显存不足而被删除，只会被换出到 Host。

### 3.3 `rank/`：跨进程一致性

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `agreement.py` | 在注意力 TP 组内协商逻辑状态身份、持久化决策、维护组 epoch | `RankAgreement`、`GroupRecovering` |
| `control.py` | 序列化控制命令并对结果达成一致 | `dispatch_rank_control` |
| `forward.py` | 前向协商键与失败 writer 的协同清理 | `admission_signature`、`abort_failed_commits` |
| `publish.py` | 事务的两阶段发布（发布决策先落盘，再提交） | `publish_transaction` |
| `recovery.py` | 校验用于恢复 worker 组的副本载荷 | `import_replica_snapshot` |
| `supervisor.py` | 新 epoch 下拆组、载入已确认快照、按决策日志重放 | `RankSupervisor`、`Restore` |

单 rank 部署时这些协商退化为直接调用，不产生集合通信。

组级故障恢复的写入顺序是固定的：`RankAgreement.decide` 先在组内收集同一份决策提案，rank 0 追加到 `state/decisions.py` 的日志并 `fsync`，barrier 之后各 rank 才执行副作用。因此任何被执行的决策都已在盘上；尾部残缺记录只会是“没人收到过回复”的决策，恢复时直接丢弃。恢复期推进 `epoch`，`incarnation` 与旧 epoch 的决策一同作废旧 `RID`/回执（`Stale session incarnation`），客户端只看到可重试的 `GroupRecovering`。

### 3.4 `session/`：会话与请求生命周期

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `worker_sessions.py` | 请求绑定、提交回执、候选状态与发布切换 | `WorkerSessions`、`Transaction`、`PreparedRequest` |
| `plan.py` | 把 SGLang 批次解析为 MemT token 行区间 | `StepPlan`、`Sample` |
| `prepared.py` | 每次前向不可变的 token/slot 元数据 | `prepare_group`、`ResolvedStateBinding` |
| `kv.py` | 与会话配对的 SGLang 流式 KV 所有权 | `open_kv`、`reset_kv`、`close_kv` |

### 3.5 `execution/`：前向执行与图实验

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `executor.py` | eager 基线：一次前向内完成所有层的读写 | `MemoryRuntime` |
| `memory_graph.py` | 只读记忆节点加入解码图捕获 | `MemoryDecodeGraph` |
| `decode_graph.py` | 可断点解码图的门禁与跨 rank 对齐 | `query_graph_allowed` |
| `prefill_graph.py` | 预填充图门禁与回退 | — |
| `graph_ownership.py` | 静态图缓冲区所有权与逐次重放绑定 | `GraphPoolOwners`、`replay_bindings` |
| `graph_stats.py` | 每种图回放/回退的计数 | — |
| `decode_overlap.py` | 分阶段选择原生 overlap，保留提交同步边界 | `install_phase_overlap` |
| `query_chunks.py` | 实验性提问分块，保持单前向原子提交 | — |
| `query_coalescing.py` | 空闲预填充边界的有限合批 | `install_query_coalescing` |
| `flash_prefill.py` | Flash DP4 预填充捕获门禁与元数据修复 | — |
| `stable_c4.py` | Flash DeepSeek C4 的稳定 top-k 选择 | — |

### 3.6 `server/`：服务端集成

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `service.py` | tokenizer 侧的会话、租约、事务编排 | `SessionService` |
| `control.py` | 控制通道上的关联请求/回执与 worker 执行 | `WorkerControl` |
| `http.py` | 安装 `/memt/*` 路由与 `/generate` 中间件 | `install_http` |
| `admission.py` | 调度前校验，确认后才结束流式响应 | — |
| `sse.py` | 有界增量 SSE 分帧 | — |
| `hooks.py` | SGLang 分配、调度、tokenizer 钩子 | `install_sglang_hooks` |
| `factory.py` | 创建配置好的池与运行时，并挂接关闭清理 | `create_state_runtime` |
| `shutdown.py` | 在 SGLang 优雅退出路径中排空 MemT 所有权 | `install_state_shutdown` |

---

## 4. 核心概念

| 概念 | 含义 | 主要位置 |
| --- | --- | --- |
| **StateHandle** | 逻辑记忆状态的唯一身份，与物理槽位解耦 | `state/types.py` |
| **StateRecord** | 逻辑状态的元数据：内容版本、GPU/Host 副本、pending 操作 | `state/types.py` |
| **content_version** | 逻辑内容版本；提交成功时推进 | `state/versions.py` |
| **GPU/Host 槽位** | 固定容量的物理存储单元，带代际防止旧租约复用 | `state/slots.py`、`state/device.py`、`state/host.py` |
| **驻留租约（lease/pin）** | 一次前向对若干 GPU 槽位的独占使用权 | `residency/types.py`、`residency/pins.py` |
| **会话（session）** | 一份独立记忆；由 session ID 与 incarnation 标识 | `session/worker_sessions.py` |
| **事务（transaction）** | 一组提交的边界；开启时只登记一个候选写目标，不复制内容 | `session/worker_sessions.py` |
| **提交回执（receipt）** | 每个 commit 请求的 PENDING/APPLIED/ABORTED 状态 | `session/worker_sessions.py` |
| **已发布 vs 候选** | 读取看 published；commit 读 published、写事务私有 candidate | `session/worker_sessions.py` |
| **候选写目标（destination）** | 事务候选只拥有“将来被写入”的槽位；首次准入/导入时才分配 GPU 槽，内容在首次成功写入前未定义 | `state/transitions.py`、`residency/manager.py` |
| **Host 锁页暂存（staging）** | 非活跃状态放 pageable DRAM，仅用一段有界 pinned 缓冲区做 H2D/D2H | `state/host.py`、`state/staging.py` |
| **epoch / incarnation** | 服务启动标识 / 会话代际，用于拒绝旧请求 | `server/service.py` |
| **RID** | `memt\|<session>\|<query\|commit:N>\|<nonce>` | `protocol/` |
| **快照** | memory-only safetensors，导出已发布状态或事务候选 | `state/snapshot.py`、`state/safetensors.py` |

---

## 5. 两条生命周期

### 5.1 控制面（不执行模型）

```text
create ──► acquire lease ──► begin transaction ──► commit(s) ──► publish
                                                     │             │
                                                     └──► abort ◄──┘
export / import 作用于“已发布状态”或“事务候选”
reset / close 在空闲会话上执行，close 还会退休原生 KV
```

1. `server/service.py` 在 tokenizer 侧维护会话、租约与事务进度。
2. `server/control.py` 把动作编码进 SGLang 已有的类型化控制消息，worker 侧执行后再回执。
3. `session/worker_sessions.py` 在 worker 内完成真正的状态操作：
   - `create`：登记逻辑空状态（或克隆来源会话），不占用物理槽位，首次准入时才物化；
   - `begin`：登记 candidate 为“纯写目标”，不复制 published 内容，也不占显存；
   - `prepare`：为 commit RID 写入 PENDING 回执并绑定 candidate；
   - 首次 commit 前向准入时给 candidate 分配 GPU 槽位；该前向从 published 读、向 candidate 写；
   - `publish`：确认所有回执后，把会话指向 candidate，并重置原生 KV；
   - `abort`：退休 candidate，published 保持不变。

### 5.2 生成面（一次模型前向）

```text
executor.begin(batch)
  ├─ StepPlan.from_batch            批次 → token 行
  ├─ residency.acquire(requests)    工作集准入，获得 pin
  ├─ validate_advance / begin_write commit 令牌
  └─ 保存本次前向的不可变绑定
executor.run_layer(layer, ...)      每个记忆层恰好执行一次
executor.finish(success)
  ├─ 校验所有层已执行、提交长度匹配
  ├─ 在 CUDA 事件上确认写入完成
  ├─ advance 回执（失败则 fail_write）
  └─ residency.release(lease, completion)
```

关键约束：`begin` 和 `finish` 之间不允许另一个前向开始；`run_layer` 必须使用准入时的 CUDA 流；`finish(False)` 也会走完整的失败清理路径。

---

## 6. 失败原子性与不变量

这些是这套代码最重要的“不能破坏”的规则，修改时请逐条确认：

1. **一个 commit 必须在一个前向内完成**。`validate_advance` 要求提交长度恰好等于该请求的总长度，完成后不能再次推进。
2. **Published 保持只读**。首次 commit 从 Published 初始化 Candidate，后续 commit 从已确认 Candidate 累积，只写事务私有 Candidate 的写槽；`publish` 只做 Handle 切换。任何写入者都不得直接修改已发布状态，因此 abort 永远能保留 published 内容。
3. **候选不复制内容**。`begin` 只登记写目标；写槽在首次准入（或快照导入）时分配，`destination` 标记在首次成功写入后清除。候选在写入前不可被读取，也不参与 LRU 驱逐。
4. **发布要求已写入的候选**。`content_version` 未超过基线的候选（从未被 commit 或 import 写过的空事务）不允许 publish。
5. **Host 池全部 pageable，只有 staging 锁页**。状态内容不常驻锁页内存；`staging_bytes` 是有界窗口，H2D/D2H 分块经由它完成。
6. **所有记忆层必须执行且只执行一次**。`finish` 会校验 `_layers == pool.storage.keys()`。
7. **pin 只在完成事件确认后释放**。GPU 异步拷贝或计算未确认前，槽位不得被复用。
8. **失败写入隔离 Candidate**。候选状态不可发布；执行租约在 GPU 完成事件确认后释放，无法确认完成的资源保持被持有。
9. **reset/close 受控制流围栏保护**。清空状态、退休 KV、关闭会话都只能在没有活动前向时进行。
10. **未知或已退休的 RID 是惰性的**。包括仍被原生调度器 abort 的请求，不产生新的状态变更。
11. **跨 rank 先协商再提交/发布**。同一会话所在注意力 TP 组的决定必须一致；单 rank 自动退化为本地路径。
12. **Host 迁移只接受已确认的最新副本**。逻辑状态不会因显存不足被删除，只会换出。
13. **纯元数据模块保持无 torch 依赖**。`state/types.py`、`versions.py`、`geometry.py`、`transitions.py` 不得引入张量库。

---

## 7. Page / Segment：记忆状态的存储与驻留设计

本节设计基准为 **General Dynamic Matrix Memory State Management V1.2**。§7.1–7.8 记录 MemT 现有分页实现，§7.9 起给出目标与验收。V1.2 的通用核心已在 `runtime/matrix/` 落地，并成为 MemT paged-contract 路径的逻辑页映射与更新事务权威（见下“实现现状”）；流式执行和统一成本账本仍待完成。

GPU 状态默认使用真分页 `PagedStatePool`。`state_layout` 仅选择 slab 或连续 backing 的物理分配方式；两者均由 `PagedStatePool` 提供页资源，经同一 matrix 编排执行。事务、HTTP 与完整 safetensors v1 格式沿用现有协议。当前仍在 Forward 前准入全部所需状态；逐层窗口、跨层复用与预取属于后续阶段。

#### 实现现状（V1.2，2026-12-06）

`runtime/matrix/` 是算法无关的通用矩阵状态管理层，已落地并通过单测与 CUDA 回归：

- **Contract 侧（纯元数据，不导入 torch/SGLang）**：`contract.py`（`MemoryContract` / `ExecutionAdapter` 协议）、`descriptor.py`（二维 `TileKey` / `Region` / `MatrixDescriptor`，含边缘 Tile 与 Layout Epoch）、`plans.py`（`AccessPlan` / `UpdatePlan` / `OperationPlan` 与执行阶段依赖）、`coverage.py`（矩形区域精确覆盖判定）、`compatibility.py`（`CompatibilityDescriptor` / `CompatibilityPolicy`，未知默认保守失效）。
- **资源侧**：`pages.py` 的 `PageManager` 复用 `state/page_pool.PagePool` 作为有界物理后端，负责页分配、引用计数、COW 复制、pin 生命周期、有界 scratch 与传输字节计数；GPU 池 + scratch 总量受 `max_bytes` 硬上限约束，超额在分配前拒绝。
- **版本侧**：`page_table.py` 持久化基数页表（结构共享，未改子树复用）、`segments.py` 的 `SegmentManager` 负责 Segment Generation、快照引用与原子发布。
- **事务侧**：`transactions.py` 的 `TransactionManager` 统一全量覆盖 / 局部 / 稀疏 / 追加 / 缩小更新；完整覆盖不先复制旧页，局部覆盖才 COW；Candidate 全部完成前不发布，失败回滚旧版本；经页表直写的 kernel 用 `mark_written` 申报覆盖范围。
- **执行侧**：`execution.py` 的 `MatrixRuntime` 按 Contract 执行 Adapter；`MatrixBindings` 提供 `read` / `write` / `write_sparse`，以及 `read_page_table` / `write_page_table`——把逻辑 Tile 映射为物理地址表，供原生 kernel 直接消费。`MatrixStep` 跨层持有读快照和候选事务，`MatrixBatchBindings` 支持混合对象及 padding 行；CUDA 页引用由 completion event 延迟释放，不为只读 Query 额外同步整条 stream。
- **现有池桥接**：`pool.py` 的 `MatrixPoolBridge` 复用 `PagedStatePool` 已分配的 `PagePool`，不重复分配 slab；按 Segment Root 缓存当前物理租约视图，Root 变化即失效。

**权威边界（避免两套管理系统）**：通用核心是 A/B/C 等矩阵记忆的**唯一**逻辑页映射 / Segment / Transaction 权威。MemT 通过 `models/common/matrix_adapter.py` 接入：paged 路径统一保留原生 Reader/Writer kernel，由 `MatrixStep` 固定跨层读快照、创建私有候选并在完成后发布；`StateRegistry / WorkerSessions` 继续负责会话与控制面，`PagePool / SlotAllocator / DMA` 继续负责物理资源与在途保护。C1–C4 已删除 paged 直连与 contiguous slot 执行路径、`matrix_contract` 开关及各模型的 slot 数值入口。Factory 恒用 `PagedStatePool`；`state_layout` 仅选择物理 backing，不改变编排和事务。通用核心不得导入任何 `models/` 算法模块，有单测强制。

**测试**：`tests/matrix/` 覆盖 A/B/C 共用管理器、COW、回滚、克隆结构共享、兼容性保守失效、核心零 MemT 依赖、页表桥接（CPU + CUDA）；`tests/integration/matrix_contract_regression.py` 在 CUDA 上验证 A/B/C 共用管理器且实测 HBM 峰值不超过声明预算；`tests/integration/state_batch_regression.py --state-layout paged --eager-only --compare <contiguous-eager>` 与 contiguous eager 路径逐张量对比；`tests/integration/path_equivalence.py` 验证两种物理 backing 的 matrix 执行与独立稠密数值基线的输出、最终状态差值均为零。`convergence_smoke.py` 用同一个 Qwen checkpoint 和相同参数通过三个启动脚本验证完整 HTTP 生命周期、快照哈希和生成分数。

### 7.1 Segment 与 Page 的职责

MemT 的状态由模型几何决定，Commit 对固定大小矩阵执行稠密读改写。Segment 负责一致性，Page 负责物理存储和寻址。

| 对象 | 当前实现 | 约束 |
| --- | --- | --- |
| Segment | `StateHandle` 对应的全部本地记忆层 | 全部层和参与 rank 成功后才确认 Commit、推进版本 |
| Logical Page | `(handle, layer, head)` 对应完整 FP32 `(K,V)` | 同一次确认的状态版本；当前没有 V 切片 |
| Physical Page | 几何桶内独立的 `PageLease` | 池身份、Generation、Pin、传输所有权和 GPU 副本版本 |
| Bundle Lease | 兼容现有准入协议的整段租约 | 记录各层 head 到物理页的映射，不持有整段 GPU 张量 |

Published 的页在 Commit 中保持只读。paged 路径通过通用矩阵编排为每次稠密 Commit 分配新的完整 Candidate 页集，不预复制或清零将被完整覆盖的旧页。只有全部层成功且写入完成后才 Publish，Abort 在计算和传输完成后回收本次 Candidate，已发布状态保持不变。

### 7.2 页形状与几何桶

```text
read[t,h,v]   = scale * sum_k q[t,h,k] * S[h,k,v]
v_new[t,h,v]  = u[t,h,v] - sum_k w[t,h,k] * S[h,k,v]
S_next[h,k,v] = 2**g_last[h,k] * S[h,k,v] + sum_t kg[t,h,k] * v_new[t,h,v]
```

第一阶段使用完整单头页，保持现有归约和舍入顺序。各层 H、K、V 来自 `StateGeometry.layer_shapes`，形状为 `[1,H,K,V]`。每个 worker 按 `(K,V)` 建立独立几何桶，不要求所有层使用同一种大小。

| 几何 | 每页有效字节 | 每头页数 |
| --- | --- | --- |
| `K=128, V=128` | 64 KiB | 1 |
| `K=32, V=32` | 4 KiB | 1 |

`state/page_pool.py` 预分配 FP32 slab，页起点按 256 字节对齐，目标 slab 大小为 2 MiB，单页大于该值时保留完整页。每页独立分配和回收，同一状态的 head 可以位于不同 slab。`state/paged.py` 管理整段到页租约的映射。

状态递推对 V 列具有可分块结构，未来可扩展为 `(layer, head, full_K, v_range)`。但 Memory 层输出的 RMSNorm 跨完整 head 的 V 维归约，整个层不能按 V Block 独立归一化。该扩展需要完整数据流、页表坐标和数值验证，目前未开放配置；具体约束见 §7.13。

### 7.3 页表与版本确认

`PagedStatePool.storage` 保存层描述符，用于几何和设备检查。所有前向由 `MatrixStep` 持有跨层读快照和 Candidate 事务，经 `MatrixBatchBindings` 从逻辑 PageRef 生成 `[samples,H]` 的 GPU int64 读写地址表。Padding 使用零地址并在内核中掩码，Step 结束即清除临时绑定。`page_table()` 仅用于物理后端和独立内核诊断，不是第二条执行路径。

每页保存自己的 Generation、执行 Pin、传输所有权和 GPU 副本版本。整段租约的 Pin/传输操作会覆盖该段全部页。`StateRegistry.inspect` 检查有效 GPU 副本中所有页的版本，版本不一致直接拒绝使用。通用 CUDA 路径用 completion event 保护地址表实际引用的页：Query 可以异步释放引用而不额外同步整条 stream；Commit 必须在事件确认写完后才能原子发布，失败或取消同样在确认后关闭绑定并回收引用。

Host 的完整连续或 mmap backing 继续由 Segment 管理，页偏移由层/head 几何确定。Host 副本版本、pending 操作和完成事件仍在 `StateRecord` 中登记；当前一次传输覆盖完整 Segment，未开放同段内多个独立页操作并行确认。

H2D 完成且操作身份、租约和缓冲区检查通过后，才确认全部目标页的版本；部分传输失败会使目标失效，保留有效来源。完成状态无法确认时保留所有权并隔离，不能复用相关页。Writer 仍按完整层覆盖与跨 rank 协商结果确认整段版本。

### 7.4 Reader / Writer 的分页执行

- Qwen、Qwen3.5 与继承 Qwen Memory 的 Nemotron：Reader 使用地址表直接读 FP32 页，Writer 在原 WY 扫描内加载源页并写入目标页，不组装完整 GPU 状态张量。
- DeepSeek Flash：Writer 直接寻址页；Reader 将需要的页转换为既有 BF16 workspace，再调用原 GEMM，以保持原有数值顺序。该 workspace 是临时计算开销。
- Snapshot、Clone 和管理操作通过 `read_layer` / `write_layer` 接口访问。`read_layer` 可临时组装单层张量；这些入口不属于分页前向计算路径。

当前页表绑定仍由整段准入和执行租约保护。GPU 页池独立于 KV cache，通过已有 SGLang pool 初始化 hook 在 KV 容量确定前预留。第一阶段不需要新增 SGLang 源码补丁。

### 7.5 迁移、I/O 合并与失败处理

LRU 以完整 Segment 为淘汰单位，H2D/D2H 根据页映射生成拷贝视图。当来源和目标的页数据都在同一 backing 内物理相邻且无填充间隙时，合并为连续 I/O extent；跨 slab 或存在对齐空隙时分别传输。它们复用既有有界 staging 和整个传输的完成事件。

GPU 热命中保留驻留页，重复 Query 不发起 H2D。脏 GPU 副本必须写回并确认 Host 最新，才能释放物理页。源和目标在 DMA 期间都被保护，失败后沿用现有 quarantine、drain、Abort 与进程组恢复协议。

页池分配失败会回滚已预留的页和 bundle。Kernel 或后续层失败时整个 Candidate 不可发布，待已启动工作完成后统一回收；Published 保持有效。

### 7.6 CUDA Graph 与逐层窗口边界

`MEMORY_DECODE_GRAPH` 使用与 eager 相同的 `MemTMatrixAdapter` 页读取入口。捕获只固定页表缓冲区和物理 slab 的所有权；回放前用当批 `MatrixStep` 快照生成地址，检查代际和内容版本。缓存键包含实际页指针，因此同一逻辑槽号在 COW 后也会刷新，查询 pin 与快照保持到 completion event 完成。

逐层流式驻留尚未实现。它需要 Step/Layer Lease、按层准入、跨 rank 的层执行协商、页级操作汇总，以及计算/DMA 事件确认后的窗口复用。单纯将 I/O 切成小页不会减少完整工作集的 HBM 占用。

已覆盖 Publish、Reset、槽代际复用、同槽 COW 换页和 Host 驻留换入的 CUDA Graph 回归。TILED 的跨层工作集复用和预取仍属于后续范围。

### 7.7 容量与性能口径

```text
pages_per_segment     = sum_layer(H[layer])
segment_payload_bytes = sum_layer(H[layer] * K[layer] * V[layer] * 4)
physical_page_bytes   = align_up(K * V * 4, 256)
gpu_state_bytes       = sum_bucket(page_capacity * physical_page_bytes)
                        + total_page_capacity * 8  # 物理地址表
```

`state/capacity.py` 与 `tools/capacity_report.py --state-layout paged` 使用同一公式，报告 payload、页数、对齐和常驻地址表。GPU pool 的 `nbytes` 与该规划一致；SGLang hook 使用对齐后的占用预留状态预算。WY/Reader workspace、批次页表和 native 模型/KV 开销仍按运行时临时开销计量。

本阶段实现物理页独立分配、寻址与保护。仍按完整工作集预留 GPU 容量，没有逐层流式驻留带来的峰值 HBM 收益。一次稠密 Commit 会改写全部页，完整快照也继续传输整段数据；不声明增量快照或少传输收益。

稠密 COW 在读取旧 Candidate 时需要一份新的完整 Candidate 页集。物理页容量按 `gpu_slots + max_inflight_commits_per_rank` 预留完整 head 页集；逻辑 bundle 槽数仍为 `gpu_slots`。这份预留已统一计入 factory、容量报告、launcher identity 和 SGLang 状态预算。连续 backing 同样包含页地址元数据。事件保护或隔离页超出声明容量时明确报 `CapacityError`，不会静默扩容。

### 7.8 当前实现与 V1.1 的差距

| 能力 | 当前状态 | 工程入口 |
| --- | --- | --- |
| MemT 完整 head 页与 Kernel 寻址 | 已实现；碎片布局、连续 Commit、padding、Host 往返和完整快照已有回归 | `state/page_pool.py`、`paged.py`、`models/common/page_access.py` |
| Extent 与传输批次分离 | 已有 slab、页视图、通用二维 Tile 和相邻页 I/O 合并；尚无完整的独立页迁移完成记录 | `runtime/matrix/descriptor.py`、`state/copy_validation.py`、`transfer*.py` |
| 副本与租约 | 已有整段 GPU/Host 版本、通用 PageRef、页 Generation、Pin 和传输保护；尚无完整的多副本独立迁移协议 | `runtime/matrix/`、`state/versions.py`、`residency/` |
| Segment 与事务 | 通用 paged-contract 已由持久化 Manifest、私有 Candidate 和原子发布接管；会话控制面保留 Handle / Base Version 协议及完整快照 Clone | `runtime/matrix/`、`state/storage.py`、`session/worker_sessions.py` |
| 通用矩阵与更新 | 已实现二维 Tile、持久化 Manifest、通用 Read/Write Set、全量/局部/稀疏/追加/缩小更新与原子提交；A/B/C 共用同一核心 | `runtime/matrix/`、`tests/matrix/` |
| 有界工作集执行 | 通用核心强制 GPU 池 + scratch 预算硬上限（峰值不得超过声明预算）；已支持 FULL_WORKING_SET 和单对象 head 子集 TILED；多对象流式、双缓冲、跨层复用仍待验收 | `runtime/matrix/pages.py`、`execution.py` |
| 兼容性、公平与账本 | 已实现 CompatibilityDescriptor / Policy（未知默认保守失效）与传输/复制字节计数；多用户公平与 tenant 配额不在研究范围内 | `runtime/matrix/compatibility.py` |

已有回归证明的是对应实现路径的正确性，不证明通用 V1.1 已完成，也不证明峰值 HBM 已降低。以下计划替代此前“先逐层窗口，再预取，最后 V 切片”的待办顺序。

### 7.9 V1.1 的目标、范围与模块边界

目标是管理矩阵记忆的成本、用户资源权益和语义失效。分页是基础设施；必须分别证明物理存储正确、逻辑版本正确，以及模型语义兼容。

V1 管理二维稠密矩阵及矩阵集合，覆盖固定形状、行列追加、缩小、局部和稀疏坐标更新。首个 GPU 集成为 MemT，首个状态后端保持 FP32；Descriptor 显式记录 dtype，未验收的类型不能隐式转换后使用。固定 Tile Shape 在一个 Layout Epoch 内不变。任意 reshape 创建新 Layout Epoch，transpose 只有在布局和执行后端明确支持时才可仅改映射。

新核心先按单进程、单 GPU + pageable Host + 有界 pinned staging 实现。SSD、跨进程持久恢复、通用分布式矩阵、多写者、Delta 执行和自适应 Tile 不纳入该通用流式版本。MemT 的完整页读取 Memory Graph 已接入当前 matrix 快照；TILED 图回放仍待独立验收。现有 MemT 多 rank、mmap、快照和决策日志路径保留；它们的已有能力不能自动作为新核心的验收证据。流式模式通过独立显式能力配置接入，不能把现有 `state_layout=paged` 静默改成新模式；新模式启动时拒绝未经验证的多 rank 和 Memory Graph 组合。

| 模块 | 提供的契约 | 不承担的职责 |
| --- | --- | --- |
| Matrix Descriptor | 矩阵 ID、shape、dtype、布局和 Layout Epoch | Memory 数学公式 |
| Page Manager | 逻辑 Tile 到 PageRef 的解析、物理副本、迁移及生命周期 | 决定模型兼容性或改变算法 |
| Segment Manager | 不可变 Manifest、持久化索引、版本继承和根引用 | 保存物理指针 |
| Transaction Manager | Base Root、读写区域、私有写入、冲突检查和原子发布 | 选择物理驻留位置 |
| Execution Planner / Adapter | 计算依赖、访问范围、数值约束与工作集计划 | 越过资源预留或发布未完成状态 |
| Resource Manager | HBM/Host 预算、预留、tenant 配额、借用和准入 | 强制回收在途资源 |
| Ledger | 实际资源行为和失效原因的归因记录 | 保存矩阵副本或串行拦截每次 GPU 访问 |

通用元数据与策略不得导入模型层或 SGLang。MemT 的 layer/head 是 Adapter 生成的矩阵身份；`full_K × V_block` 是 MemT 的 Execution Tile，不能成为通用 Page Manager 的固定形状。

### 7.10 三种存储粒度与版本身份

```text
MatrixDescriptor = (matrix_id, shape, dtype, layout_epoch, tile_shape, layout)
LogicalTileKey   = (matrix_id, layout_epoch, tile_row, tile_col)
PageRef          = (page_id, content_revision)
PageObject       = (PageRef, dtype, stored_shape, payload_bytes, checksum, dependencies)
PhysicalExtent   = (extent_id, location, capacity_bytes, allocation_generation)
PageResidency    = (PageRef, extent_lease, offset, replica_revision,
                    validity, pending_operations, execution_pins,
                    transfer_owners, last_use_events)
TransferBatch    = (operation_id, page_operations, direction, dependencies, completion)
```

Logical Tile 用于坐标、读写集和失效定位；PageObject 表示确定的逻辑内容；Physical Extent 负责物理分配；Transfer Batch 负责 DMA 提交与完成汇总。一个 extent 可装多个页，回收单页只归还对应子区间；全部子区间可回收后才释放 extent。传输批次可包含多个不连续拷贝，同一完成事件不意味着它们组成一次连续 DMA。

Published PageObject 不可变。替换内容创建新 PageRef，迁移不改变 PageRef。边缘 Tile 的有效范围由 Descriptor 和页内容共同校验，填充区不得暴露为有效坐标。扩展原边缘 Tile 时构造新页，保护旧版本；缩小通过新 Descriptor/Manifest 限制可见范围，延迟回收无引用数据。

必须分别维护以下身份，不能共用一个 Generation：

| 身份 | 解决的问题 |
| --- | --- |
| Allocation Generation | extent/子区间回收复用后的陈旧租约 |
| Content Revision | PageRef 所引用的确定内容 |
| Segment Generation | 整个 Memory Object 的提交版本 |
| Layout Epoch | 逻辑坐标与布局规则变化 |
| Model Semantic Revision | 请求使用的模型和读写语义，与内容物理完整性独立 |

**共享旧页的 Content Revision 不要求等于新 Segment Generation。** Manifest G1 可以继续引用 G0 中未改变的 PageRef；副本校验必须针对叶节点引用的 PageRef，不能强制所有页随每次发布改成同一版本号。

### 7.11 页副本协议与安全回收

对某个 PageRef，只有持有相同内容修订且完成写入/传输确认的副本才可读。Host 与 HBM 可以同时为最新副本，“权威性”从 PageRef、replica revision、validity 和 pending operation 推导，不再另设可能与这些字段矛盾的单一 authority 布尔值。

| 事件 | 副本变化 | 可回收条件 |
| --- | --- | --- |
| Host 最新，提交 H2D | Host 保持有效，目标 HBM 为 INFLIGHT | 两端由传输租约持有 |
| H2D 确认成功 | Host/HBM 均为该 PageRef 的有效副本 | HBM 无执行/传输引用时可释放 |
| 私有 Draft 页写入 | pending write epoch；旧 Host 副本不得解释为新内容 | 写入确认前不得发布或释放目标 |
| 写入确认 | Draft 新修订的 HBM 最新，旧 Host 副本过期 | 必须先保留另一份有效新副本才能淘汰 HBM |
| D2H 确认成功 | Host 成为有效新副本 | 最后使用事件完成后可释放 HBM |
| DMA 部分失败 | 目标无效，已确认来源保留 | drain 后释放失败目标，不能提升版本 |
| 完成状态无法确认 | 相关 extent、子区间和引用进入 quarantine | 保持持有；不以超时作为可复用证明 |

每个页操作登记预期 PageRef、源/目标租约及 Allocation Generation、operation ID、write epoch 和完成事件。批次只有全部必要页确认成功，才能产生整批成功回执；失败目标不进入 Manifest 的可发布集合。

私有页更新后，“Host 过期”仅指该私有页新修订的副本；其他 Root 引用的旧 PageRef 及其有效副本保持有效，不能因新版本产生而一起失效。

引用分别计量：Manifest 索引引用、事务引用、请求/执行 Pin、DMA 引用和物理副本。没有 Segment 引用不代表 DMA 已结束；HBM 缓存可在存在逻辑引用时换出，但必须保留有效来源。只有逻辑引用清零且全部使用已确认结束，才能销毁页内容及最后副本。

Dirty Tracking 按声明的写集和成功写回执保守标记“可能改变”。不强制逐字节比较整个矩阵来证明变化；只有 Adapter 能证明内容未变时才复用原 PageRef。MemT 稠密 Commit 默认覆盖全部状态页，不声明稀疏写回收益。

### 7.12 Persistent Manifest 与更新事务

```text
Segment    = (object_id, segment_generation, manifest_root)
Manifest   = (matrix_descriptors, persistent_page_table_root,
              compatibility_descriptor, metadata)
Transaction = (base_root, base_generation, read_regions, write_regions,
               shape_delta, private_draft_root, reservation_ticket)
```

采用固定分支数的持久化 radix 页表，以逻辑矩阵/Tile 坐标编码为键；具体编码须稳定且包含 Layout Epoch。修改 d 个叶节点只复制必要索引路径，未修改子树共享；不得先展开全部叶节点再重建根。Root/索引节点的结构引用与页生命周期分开计量，避免每次 Commit 扫描全部页做引用增减。根校验利用已验证不可变子树和新路径覆盖信息，完整遍历作为额外审计，不进入每次小更新的必经路径。

V1 每个对象单写者、多读者。读请求持有不可变 Root 和模型语义版本；多矩阵事务共享一个根发布点。Commit 在锁或等价 CAS 临界区重新核对 Base Root/Generation、模型语义版本、写入覆盖、有效来源及 shape/layout，全部通过才一次切换 Active Root。旧事务不能覆盖新 Root。

| 更新种类 | V1 写入策略 |
| --- | --- |
| 全量/整页覆盖 | 直接分配新目标页，Kernel 从来源计算新内容，不预先复制目标页旧数据 |
| 部分页覆盖 | 页级 COW，保留未修改区域并应用更新；未触及页共享原 PageRef |
| 稀疏坐标更新 | 映射到受影响 Tile，合并同页更新后使用上述策略 |
| 行列追加 | 分配新增页；扩展旧边缘页使用 COW，更新 Descriptor 与 Root |
| 缩小 | 发布新的可见范围，旧 Root 读者继续有效，引用释放后回收 |
| 独占原地更新 | V1 仅允许无共享引用、无读者/DMA 的事务私有 Draft；写失败则丢弃整个私有结果 |
| Published 原地更新 | V1 不开放；没有读者仍不足以保证失败恢复，需另有 Undo/Shadow 协议才能引入 |
| Delta | 保留带操作语义的策略接口，V1 不执行 Delta Log；后续必须规定长度、读放大、合并期限和失败回滚 |

MemT 统一通过 matrix 编排，每次稠密 Commit 都创建新的完整 Candidate 页集。私有 Draft 在快照或其他版本继续引用其页期间不能独占修改。事务内一次 Commit 的失败使整个事务不可发布；V1 不承诺恢复失败 Commit 之前的私有中间状态。

跨对象 `MatrixStep` writer 以 source 的已持有快照为内容基线，同时登记 target 当前 Root 作为冲突基线；Candidate 分配或执行失败、主动 Abort 都不改变 target 的 Active Root。Commit 再次确认 target 基线未变化后才发布新 Root，并释放旧 target 根引用；source 的 Active Root 保持不变。

### 7.13 AccessPlan、Kernel 接口与 MemT V Block

Adapter 必须声明 `read_regions`、`write_regions`、`execution_tiles`、依赖 DAG、逐阶段 workspace、最大同时活动页、数值规则和安全释放边界。Page Manager 根据逻辑区域解析实际页集合。无法证明范围的 Adapter 使用全矩阵保守计划，不能申请较小工作集后让 Kernel 越界访问。

执行能力分为 `full_working_set`、`independent_tiles`、`ordered_reduction`，只有通过验证的 Adapter 才可声明后两种。Read/Write Set 声明不是自动访问隔离；开发验证须以边界 canary、未写区域对比、完整状态对比及可用的 GPU 访问检查工具检查声明。生产执行绑定固定的 Adapter/Kernel/访问契约版本，不接受任意调用方随请求提交未经验证的范围。

通用接口采用 `acquire_window → pack_or_bind → execute → confirm → release`：窗口描述符显式携带逻辑偏移、有效形状、物理 stride、PageRef/租约和依赖事件。默认后端允许 Gather/Pack 到有界连续 scratch；已有 Qwen 页寻址路径保留为 Adapter 后端。两者共用生命周期协议，根据正确性与实测成本选择，不要求退回全部 Gather，也不要求所有新算法改成页寻址内核。

**MemT 源码约束与第一条验证路径：**

1. Qwen 的 `models/qwen/layer.py` 先执行 QKV、门控投影和 Q/K 归一化；保留已有 GEMM 形状、stride、BF16 转换位置，先计算可复用的系数，再按 V 范围访问状态。
2. `models/common/state_scan.py` 的 WY 状态递推已有 V tile 维度；每个 tile 保留完整 K 归约及原 token/chunk 顺序。该结构支持验证分块假设，不能据此声称 Host/HBM 流式执行已实现。
3. `MemTRMSNormGated` 对完整 head 的 V 维求均方值。各块的原始读出先填入完整 `[tokens,H,V]` 读出缓冲区，之后按原实现一次归一化和门控；不得在每个 V Block 上分别做 RMSNorm，也不在 V1 改成分块统计归约。
4. 原生后续私有 Candidate 原地累积时，同一 V Block 的 Reader 必须先读旧块，再允许 Writer 覆盖该块。确认 D2H 和最后使用事件后才可复用窗口。首次 Commit 及通用 paged-contract 的每次稠密 Commit 都将 Published 来源与 Candidate 目标分开。
5. Flash 的 `models/deepseek/ops/_triton/wy.py` 共用方阵维度 D，当前 Reader 也会 Gather 完整 head 的 BF16 状态。不能直接传入矩形 `K × V_block` 并声称原 Kernel 可用；须显式适配独立 K/V、原始 stride 和 V offset，单独验证 GEMM 舍入与最终状态。
6. 单层 Qwen 验证通过后再接完整多层 Forward，随后验证 Flash/Nemotron 各自适配路径。每个不支持流式的路径保留全工作集回退；回退超预算时明确拒绝，禁止静默扩大池。

完整执行顺序为：预计算投影/系数 → 加载完整 K 的 V Block → Reader 写入读出向量对应范围 → Writer 生成私有目标块 → 确认并写回 → 复用窗口 → 汇齐读出向量 → 原有完整 head RMSNorm/门控 → 所有层及事务完成后发布。Query 跳过 Writer 和脏块写回。

Storage Tile、Execution Tile、Update Region 保持独立。一个 `full_K × V_block` 窗口可由多个逻辑二维 Tile 组装；首个 MemT 布局可选择 `(K,Bv)`，通用核心不读取 q/w/kg/g，也不假定 K/V 相等。

### 7.14 多资源预留、预算与回压

准入票据必须一起覆盖 HBM 活动窗口、scratch、页表、对齐、staging、Host 新页、Manifest 新节点及元数据。事务开始执行前，先解析或保守估计 Write Set，并预留完成它所需的 Host 容量；未知写集按全矩阵计费。新版本可逐块生成到已预留的 Host，不要求在 HBM 同时保存两个完整版本。

```text
B_HBM_managed = physical_extents + execution_scratch + device_page_tables
                + alignment + in_flight_or_quarantined_buffers
B_Host       = backing_pages + private_candidate_pages + pinned_staging
               + host_scratch + manifests_and_metadata
```

同一 backing 上的页视图只计一次物理容量；预留票据记录尚未物化的容量承诺，不重复算成实际分配。Pinned staging 单独设上限。预取使用同一票据中的额外窗口，不能隐式扩大预算。容量不足时区分“最小执行工作集超过硬上限”与“可等待资源暂被使用”：前者立即拒绝或选择已验证的更小 Tile，后者进入有界准入队列。

流式 GPU 池按并发执行窗口及其几何规划，不再按“全部状态 × 全部层”预分配。状态窗口和可界定的 workspace 上限必须在 SGLang 确定 native KV 容量之前预留；不得保留旧完整 GPU 池后再额外分配一组流式窗口。权重、KV 和其他 native 资源仍由其原预算负责。

预留采用全局固定资源顺序和全有或全无的票据获取；拿不到完整票据则归还本次临时资源，不持有一半新页再等待另一半。页池锁内不等待 GPU 事件。执行中只能使用已预留容量，不因 COW 临时申请无预算的空间。空间、计算或 DMA 失败后，旧 Active Root 不变，私有资源按完成状态清理或隔离。

事务可长时间持有 Host 候选页配额；HBM 执行配额按有界 Step/Window 租约获取，不能把整次长事务的全部页永久 Pin 在 HBM。初版先用单窗口串行路径证明预算，再加入双缓冲并重新核算 source、destination、Reader workspace 和 DMA 在途资源。不得用“两个 Buffer”代替实际峰值预算。

容量报告同时给出 managed pool 上限、实际分配、逻辑 live bytes、预留承诺、quarantine、scratch 与进程整体 CUDA 峰值。测试使用包含权重和 KV 的真实可用余量配置状态预算，不能把 PyTorch 缓存分配器保留量与实际活动数据混为一谈。

### 7.15 CompatibilityPolicy 与失效发布

Compatibility Descriptor 记录 schema、update/read semantics、Layout Epoch、dtype、producer/consumer model semantic revision，以及相关权重/算子/上游输入生成组件的依赖指纹。模型名字、patch_id、矩阵坐标和配置文件哈希都不足以单独证明兼容；依赖身份必须能绑定实际加载的组件。

Adapter 的策略接口为 `check(old_manifest, target_model) → classification/evidence`、`affected_regions()`、`transform()`、`validate()`。结果限定为 Reusable、Transformable、Invalid、Unknown。精确依赖相同可由已验证规则复用；转换只能执行已登记且经过数值验证的确定算法。Unknown 默认禁止目标模型消费，可以另行验证或重建，不能默认当作兼容。

局部失效使用依赖传播闭包，包括产生该记忆时的隐藏输入来源、共享归一化/门控以及上游层变化；不能只检查当前矩阵所属层。无法证明闭包范围时整对象失效。没有历史输入或有效重建方法时，保留明确的不可用状态，不能以全零初始化冒充恢复；冷重置是单独、显式的语义动作。

转换/重建构造私有新 Root，全部必需页兼容且有效后才发布。模型切换与可消费 Manifest 的绑定必须一致，请求 Pin 的模型语义版本不能在执行中被换掉。旧 Root 只有配对的模型仍可用时才允许继续服务；不得因转换失败让新模型回退读取不兼容旧 Root。

### 7.16 Tenant 公平与成本账本

tenant_id 是独立资源主体，可拥有多个 session/object；归属由服务端受信任映射确定，不能把每个新建 session 自动作为一个新配额用户。V1 共享可限于同 tenant 的 Clone，跨 tenant 页共享与分摊不在首版范围。

每个 tenant 记录基础 HBM/Host 配额、实际驻留、借用、执行 Pin、DMA、事务预留和等待时间。基础 HBM 权益总和不得超过扣除系统窗口/元数据预算后的可分配容量；借用可使用空闲用户暂未使用的权益对应容量，但不能占用活动票据已预留的资源。基础用户有新需求时，首先回收无 Pin、无 DMA 且可安全迁移的借用缓存，执行资源等待安全边界后归还，不能承诺即时抢占。

调度采用每 tenant FIFO、tenant 间轮转、最大并发事务/请求数和基于单调时钟的等待老化。就绪 tenant 在每轮至多获得配置的有界执行份额；超龄且可准入的队首优先。为旧等待请求保留即将释放的必要资源，避免不断被新小请求抢走。调度选择与回收应有稳定的 tie-break，不引入预测模型。

V1 以 Adapter 声明的安全边界调度；不支持暂停的路径在请求边界轮转，并限制请求 token/提交块规模，不宣称 Kernel 抢占或无条件 P99 上界。最小工作集超配额且无法合法借用的请求应明确拒绝或等待有界超时。资源公平按字节与 byte-time 统计，服务公平另计等待时间、完成量与执行时间，不能以页数替代。

| 行为 | V1 归因 |
| --- | --- |
| 私有/同 tenant 共享页驻留 | 所属 tenant，物理数据计一次 |
| 请求触发的 H2D/D2H、等候 | 发起请求的 tenant |
| COW、追加、转换与重建 | 所属更新/迁移任务及 tenant；系统发起任务另外标记 |
| 通用页表与调度器公共开销 | 系统成本 |

Ledger 异步或批量记录 HBM byte-seconds、传输字节/时间、旧内容复制字节、新内容生成字节、Manifest 节点分配、workspace、等待和失效原因。COW 复制放大与算法必需的新状态写入分开报告。先输出成本向量，不把不同单位无权重相加，也不为记账额外保存矩阵数据。

### 7.17 失败模型与发布不变量

| 失败点 | 必须保持的行为 |
| --- | --- |
| 预留或分配失败 | 不开始 payload 更新；释放本次临时预留，旧 Active Root 不变 |
| Kernel/访问契约失败 | 整个事务不可发布；源版本不变；等待已发起工作或 quarantine |
| DMA 部分失败/迟到事件 | 不确认目标 PageRef；检查 operation/租约代际，不让旧事件确认新分配 |
| 任一层、矩阵或 Tile 缺失 | 不产生完整执行回执，不切 Root |
| Base Root 或模型语义版本冲突 | 拒绝 Commit，不能覆盖新版本 |
| Root 切换后清理失败 | 已发布结果保持生效；旧资源进入延迟清理，不把成功发布回滚成未提交 |
| 进程崩溃 | 新单 GPU 核心不承诺自动恢复内存状态；持久恢复必须另验数据与日志的原子顺序 |

必须保持：坐标覆盖唯一且完整、已发布内容不可变、多矩阵根原子切换、执行保持声明的数值规则、最后有效副本不丢失、在途资源不回收、模型兼容性通过后才消费。现有 safetensors、mmap 和决策日志分别有其用途，不能仅因文件存在便推导出完整页数据的崩溃一致性。

### 7.18 实施顺序与项目化落点

以下是新的八阶段计划，全部以待实施/待验收登记。阶段 1 的源码约束已做静态核对，受限 HBM 的运行证明尚未完成；现有 §10 的分页回归不能代替它。每阶段在原测试入口增加有意义的验证，通过后才接依赖阶段。

| 阶段 | 交付与通过条件 | 主要依赖 |
| --- | --- | --- |
| 1：源码契约与单层验证 | 冻结 Qwen 的投影/Reader/Writer/RMSNorm 边界；完整矩阵大于 GPU 窗口预算，逐 V Block 输出和最终状态满足原数值标准，测出实际峰值 | 当前连续与分页基准 |
| 2：通用矩阵与 Segment | Descriptor、二维 Tile、独立 PageRef、持久化页表、结构引用；三类矩阵重组正确，单页更新只复制索引路径，旧 Root 有效 | 阶段 1 的接口约束 |
| 3：页副本与资源票据 | 单页版本/operation、Host/HBM 副本、批次 DMA、全有或全无预留；部分失败和迟到事件安全，空间与引用回到稳定值 | 阶段 2 |
| 4：事务与更新 | 全覆盖直写、部分 COW、稀疏坐标、追加/缩小、私有独占、Root 冲突检查；故障不改变 Active Root | 阶段 2–3 |
| 5：MemT 完整流式接入 | Step/Window Lease、跨层复用、连续多 Commit、Query、Clone/Reset/完整快照；先串行再双缓冲，Flash/Nemotron 单独验收 | 阶段 1–4 |
| 6：兼容性与失效 | Policy、依赖闭包、四类结果、转换验证和模型/Root 绑定；局部与全量失效、Unknown 不误复用 | 核心依赖阶段 2–4，MemT 策略验收依赖阶段 5 |
| 7：用户资源与账本 | tenant 身份、配额/借用/归还、轮转与老化、Host/事务预算、成本归因；竞争和长请求场景验证 | 阶段 3–5，与阶段 6 的策略实现解耦 |
| 8：系统对照与发布验收 | 完成 §7.19 的需求矩阵；对比连续驻留、现有整段 Host 换入换出、单/双窗口；报告收益、代价和不支持范围 | 阶段 1–7 |

阶段 1 只做有界单层执行验证，不把临时验证调度器当作最终 Page/Transaction Manager。正式核心接口由阶段 2–4 承接。数值与故障验证贯穿各阶段，阶段 8 汇总系统证据。

通用核心已落在 `runtime/matrix/`；现有 `state/` 作为资源后端（`PagePool` / DMA / Host）复用，HTTP 和 safetensors v1 不因内部重构自动改格式：

| 已实现模块 | 单一职责 |
| --- | --- |
| `contract.py` | `MemoryContract` 与 `ExecutionAdapter` 协议边界 |
| `descriptor.py` | 矩阵、二维 Tile、布局与坐标验证（无 torch） |
| `plans.py` | `AccessPlan` / `UpdatePlan` / `OperationPlan` 与执行阶段依赖 |
| `coverage.py` | 逻辑矩形区域的精确覆盖判定 |
| `compatibility.py` | 兼容性描述、策略协议与保守失效判定 |
| `pages.py` | `PageManager`：物理页分配、引用、COW、pin、scratch 与成本计数 |
| `page_table.py` | 持久化基数页表（结构共享） |
| `segments.py` | `SegmentManager`：Generation、快照、原子发布、结构共享 |
| `transactions.py` | `TransactionManager`：Candidate、COW、Commit、Rollback |
| `execution.py` | `MatrixRuntime` 与 `MatrixBindings`（含页表桥接） |

GPU/Host 数据操作复用现有后端或放入对应迁移模块，模型公式留在 `models/<family>/` 的 Adapter，流式编排留在 `runtime/execution/`。纯元数据文件不引入 torch/SGLang。避免把上述职责集中到 `paged.py` 或继续扩张 `executor.py`。

测试按子包镜像源码（`tests/state/`、`tests/residency/`、`tests/matrix/` 等）与 `tests/integration/`；新核心确有独立职责时采用正式单测命名，不创建 smoke/probe/debug 脚本。容量继续使用 `tools/capacity_report.py`，性能继续复用现有基线入口，报告写 `/tmp` 或显式输出目录。单卡验证最多运行两个自建 GPU worker，优先串行。

### 7.19 需求覆盖与最终验收

| 编号 | 要求 | 必须提交的证据 |
| --- | --- | --- |
| R1 通用性 | 同一核心管理固定持续更新、动态增长、局部/稀疏更新三类矩阵 | 同一 Page/Segment/Transaction API 下的数据重组、边缘 Tile 和历史 Root 对比；核心不导入 MemT 算法 |
| R2 工作集成本 | 完整记忆大于配置的 GPU 状态工作集预算，仍可正确执行 | 在同一固定预算下完成 Query、多次 Commit、Publish/Abort；实测 managed HBM 峰值不超票据，报告整体进程峰值；超大完整工作集回退明确拒绝 |
| R3 复制与迁移成本 | 局部更新共享未改页，完整覆盖不先复制旧目标，热命中不重复 H2D | 物理复制/生成/传输字节、索引新节点数与旧 Root 可读性；披露 MemT 稠密 Commit 的完整写入成本 |
| R4 原子性与生命周期 | 不完整状态不发布，在途和最后有效副本不丢失 | 分配、Kernel、DMA、Root 校验和清理故障注入；迟到事件、代际复用、最终内容/引用/预算检查 |
| R5 数值语义 | 输出和记忆状态都符合原始算法 | 先以既有部署后端为逐位一致基准，并用原始公式/高精度参考检查数学语义；覆盖 Reader、每次 Commit 最终状态和多步累积；任何例外需预先定义误差指标/阈值及任务质量验收，不能测试失败后放宽阈值 |
| R6 兼容失效 | 语义不兼容数据不能复用，可证明无影响的区域可保留 | 精确相同、可转换、局部影响、上游共享影响、Unknown、转换失败和无重建来源场景；记录判定证据及原子发布结果 |
| R7 多用户公平 | 基础配额可获得服务，借用在安全边界归还 | 大小用户竞争、长事务、持续到达、多 session 同 tenant 场景；报告 byte-time、等待分布、服务量、配额达标、借用归还与有界超时，不能以全局 LRU 代替 |
| R8 Host 与总预算 | HBM、pageable Host、pinned staging、候选页和元数据均有界 | Host 不足时执行前回压；双缓冲和 quarantine 被计费；已确认完成的重复成功/失败周期没有资源增长，未确认资源保持计费并触发回压 |

对照必须固定 checkpoint、输入序列、数值设置、用户负载、HBM/Host 预算，分别报告吞吐、P95/P99、传输量、HBM byte-time、冷/热状态和元数据成本。降低峰值不等于提高吞吐，新增 PCIe 流量与等待时间也必须报告。

流式峰值测量时不得在 GPU 另存完整输入矩阵或完整 oracle 状态绕过池预算。基准与流式臂串行运行，基准结果先归档到 CPU 并释放 GPU 引用；同步后重置峰值计数，再测流式臂。报告活动分配与 allocator 保留量，并以管理器分配账目交叉检查，防止“窗口很小但池外仍有完整矩阵”的假收益。

完成设计覆盖不等于完成需求。当前 V1.1 已给出 R1–R8 的实现契约和验证入口；代码仍处于 §7.8 的状态。只有逐项提交证据后才能登记“已解决”。相关工作与 CUDA VMM/普通 Buffer 等系统能力的对照另行开展，Page Table、COW、Manifest 或 DMA 双缓冲本身不作为已证明的研究创新。

---

## 8. 使用方式

### 8.1 启动与自检

```bash
# 在 inference/ 目录
python -m memt_stack.inference.launch --model-path /models/MemT-1.0-Nano --dry-run
sh start_memt_nano.sh /models/MemT-1.0-Nano
```

`--dry-run` 只校验模型与运行时配置，不加载 SGLang 或权重。

### 8.2 Python 客户端与 HTTP

完整示例见 [README_zh.md](README_zh.md) 的“Python 客户端”和“HTTP 接口”章节。客户端负责自动携带 epoch、租约和 RID；一般不需要直接调用 `runtime/`。

### 8.3 低层运行时（集成与测试）

```python
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.execution.executor import MemoryRuntime

pool = StatePool(
    {2: (1, 1, 2, 2)},          # layer -> (layers, 1, heads, dim)
    max_sessions_per_rank=3,
    max_inflight_commits_per_rank=2,
    device="cpu",
)
runtime = MemoryRuntime(pool)
runtime.worker_sessions.create("s1")
runtime.worker_sessions.prepare("memt|s1|query|n1")
plan = runtime.begin(batch(["memt|s1|query|n1"]))
runtime.run_layer(2, hidden, output, compute)
runtime.finish(True)
```

`batch`、`compute`、`hidden/output` 的构造见 `tests/state_fixtures.py` 与 `tests/test_state_forward.py`；注意 `pool` 中声明的每个记忆层都必须在 `finish` 前执行一次。

### 8.4 单用户基线评测

`tools/single_user_baseline.py` 把“完整 runtime 路径”与“直接调用 memory block 的裸 kernel 路径”放在同一进程内对比，输出 Query/Commit 的中位/P90 延迟、结构字节数、Host 迁移字节与候选拷贝字节（当前为 0）。

```bash
# CPU：参考实现，只验证评测管线与结构账目
python tools/single_user_baseline.py

# CUDA：真实 memory block，输出可用的内核延迟与 HBM 账目
python tools/single_user_baseline.py --checkpoint /models/MemT-1.0-Nano \
    --device cuda --iterations 50

# 打开 pageable Host 驻留，计量换入换出字节
python tools/single_user_baseline.py --device cuda --host --checkpoint /models/MemT-1.0-Nano
```

`measured_hardware=false` 表示当前只是 CPU 参考模式，延迟仅反映元数据开销，不可当作内核性能。

### 8.5 指标导出

Worker 侧维护 `RuntimeMetrics`（计数器 + 有界延迟直方图），HTTP 侧暴露 Prometheus 文本：

```bash
curl -s localhost:30000/memt/metrics
```

| 指标 | 类型 | 含义 |
|---|---|---|
| `memt_sessions` | gauge | 当前会话数 |
| `memt_open_transactions` / `memt_active_requests` | gauge | 未完成事务与前向内请求数 |
| `memt_states` / `memt_retired_states` | gauge | 逻辑状态总数 / 待回收数 |
| `memt_gpu_slots_free` / `memt_gpu_slots_total` | gauge | 显存槽位占用 |
| `memt_host_slots_free` / `memt_host_slots_total` | gauge | Host 槽位占用（配了 Host 池才有） |
| `memt_staging_bytes` | gauge | 锁页暂存窗口大小 |
| `memt_pinned_slots` | gauge | 被活跃租约 pin 住的槽数 |
| `memt_pending_transfers` | gauge | 未完成的 H2D/D2H |
| `memt_admission_total` / `memt_admission_failed_total` | counter | 准入成功/彻底失败（含 `writes` 标签） |
| `memt_admission_retry_total{reason="pin_conflict"}` | counter | 因 pin 冲突重试 |
| `memt_eviction_total` / `memt_writeback_total` | counter | LRU 换出 / 脏页回写 |
| `memt_transfer_total` / `memt_transfer_bytes_total` | counter | 按 `direction="h2d"/"d2h"` 的传输次数与字节 |
| `memt_publish_total` / `memt_publish_milliseconds` | counter + histogram | 发布次数与耗时 |
| `memt_abort_total` / `memt_transaction_begun_total` | counter | 事务开始/放弃 |
| `memt_forward_total{commits}` / `memt_forward_tokens_total` | counter | 前向步数与 token 行数 |

多 rank 部署用 `rank` 标签区分，不做跨 rank 累加（TP 各 rank 各自持有分片，累加会重复计数）。

### 8.6 容量规划与演练

启动前先做静态容量校验，不通过直接拒绝启动（避免分配几千兆后才 OOM）：

```bash
# GPU-only：槽位 = 物化状态上界 + commits（默认物化上界等于会话数）
python tools/capacity_report.py --sessions 8 --commits 2 --gpu-budget-gb 32

# 1000 个逻辑会话，但同一时刻只允许 64 个持有字节
python tools/capacity_report.py --sessions 1000 --materialized 64 --commits 2

# Host 驻留：GPU 槽位是物理量，必须用 --gpu-slots 显式声明
python tools/capacity_report.py --checkpoint /models/MemT-1.0-Nano \
    --sessions 1000 --materialized 64 --commits 2 \
    --host-slots 66 --gpu-slots 3 --gpu-budget-gb 32
```

容量口径按“物理槽位为权威、逻辑会话只做上限”计量：

- `create` 只登记逻辑状态，不占物理槽；首次用于 query/commit 时才物化（`StateRegistry.materialize`）。因此**逻辑会话数不再是最坏情况的计费基数**。
- GPU-only：`gpu_state_slots` 未显式配置时 `= 物化上界 + commits`；显式配置时以物理槽位为准（报告标注 `declared physical`）。槽位至少 2（一次提交的 source 与 destination）。
- Host：`host_state_capacity >= commits + 1`，`max_materialized = host_state_capacity - commits`；不再要求 Host 覆盖全部逻辑会话。GPU 槽位仍按 `max_running_requests + min(max_running_requests, commits)` 校验。
- 物化预算耗尽时，首次使用抛 `CapacityError("Materialized state budget exhausted...")`，让客户端看到的是容量错误而不是超时。
- 报告同时给出“逻辑会话上界 / 物化上界 / 槽位来源”，任一超预算返回非零；`--host-slots` 非零却缺 `--gpu-slots` 直接报错。`create_state_runtime` 启动时用同一套计算并写日志。

长稳/恢复演练（CPU 可跑，`--device cuda` 换真机）：

```bash
python tools/memt_drill.py --iterations 200 --abort-every 5 --recover-every 20
```

它会持续 query/commit/publish，周期性 abort（校验 published Handle 与版本不变）、周期性 snapshot 导出→关闭→重建→导入（校验内容逐字节一致），结束时断言 `leaked_slots == 0`。

多进程组恢复演练（Gloo + CPU StatePool，2 进程，真实 `SIGKILL`）：

```bash
python tests/integration/multiprocess_recovery.py
```

在“prepare 发布”“commit 发布决策”“恢复期快照导入”三个点各杀一次 rank 1，然后用新进程组从已确认快照 + 决策日志恢复。断言：同一事务最多发布一次；恢复内容与快照逐字节一致；旧 epoch 的 `incarnation` 被拒绝为 `Stale session incarnation`；`leaked_slots == 0`。决策日志通过 `memt_runtime.decision_log_directory` 或 `MEMT_DECISION_LOG_DIRECTORY` 指定，每个注意力 TP 组写 `tp-<首 rank>.jsonl`。

---

## 9. 想改功能，从哪里开始

| 目标 | 首选文件 |
| --- | --- |
| 启动参数、模型识别、配置校验 | `launch.py`、`validation.py`、`runtime/config.py` |
| 新增/修改 HTTP 路由 | `runtime/server/http.py`、`runtime/server/admission.py` |
| 控制动作语义 | `runtime/server/service.py`（前端编排）、`runtime/server/control.py`（worker 执行） |
| 会话、事务、提交回执 | `runtime/session/worker_sessions.py` |
| 批次到 token 行的规划 | `runtime/session/plan.py`、`runtime/session/prepared.py` |
| 前向中的记忆读写与提交 | `runtime/execution/executor.py` |
| CUDA Graph 捕获与回放 | `runtime/execution/*_graph.py`、`graph_ownership.py`、`flash_prefill.py` |
| GPU 准入、LRU、换入换出 | `runtime/residency/manager.py`、`policy.py`、`migration.py`、`pins.py` |
| Host 容量与预留 | `runtime/residency/config.py`、`runtime/state/host_budget.py` |
| 状态类型与版本规则 | `runtime/state/types.py`、`runtime/state/versions.py` |
| 物理槽位、页池与张量池 | `runtime/state/slots.py`、`device.py`、`page_pool.py`、`paged.py`、`host.py` |
| 同步/异步拷贝 | `runtime/state/copy.py`、`transfer*.py` |
| 快照格式与导入导出 | `runtime/state/snapshot.py`、`safetensors.py` |
| 多 rank 一致性 | `runtime/rank/agreement.py`、`control.py`、`publish.py`、`recovery.py` |
| 组级故障恢复与决策日志 | `runtime/rank/supervisor.py`、`runtime/state/decisions.py` |
| 模型层接入 | `models/common/hooks.py`、`models/*/model.py` |
| 关闭与失败清理 | `runtime/state/reclamation.py`、`rank/forward.py`、`server/shutdown.py` |

---

## 10. 验证命令

```bash
cd inference

# 单元测试（不需要 GPU，集成测试默认跳过）
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -q -p no:cacheprovider --ignore=tests/integration

# 语法检查，直接解析源文件
python - <<'CHECK'
import ast
from pathlib import Path
for root in ('memt_stack.inference', 'tests', 'tools'):
    for path in Path(root).rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
CHECK

# 确认运行时导入不会加载 SGLang
python -c "import memt_stack.inference.runtime, sys; assert 'sglang' not in sys.modules"
```

最近一次源路径回归使用 `MEMT_NO_AUTOTUNE=1 MEMT_TEST_REQUIRE_CUDA=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=inference python -m unittest discover -s inference/tests`，共 249 项测试通过（2026-12-05，RTX 5090）。开启 `MEMT_EXPERIMENT_FUSED_WY_U=1` 后，5 项 Reader/Writer 测试也通过。

分页集成回归复用现有入口。在 `inference/` 下设置 `PYTHONPATH=.`、`PYTHONDONTWRITEBYTECODE=1`、`MEMT_NO_AUTOTUNE=1`，并将下面的 checkpoint 路径替换为本地完整目录：

```bash
# 六种配置下的连续布局基准与分页结果精确对比，包含混合批次和 padding
python tests/integration/state_batch_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --eager-only \
    --output /tmp/memt-contiguous-batch.json
python tests/integration/state_batch_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --eager-only --state-layout paged \
    --compare /tmp/memt-contiguous-batch.json --output /tmp/memt-paged-batch.json

# 热命中不发起 H2D，脏页淘汰/重载与常驻基准保持精确一致
python tests/integration/residency_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --state-layout paged \
    --output /tmp/memt-paged-residency.json

# 主进程加一个子进程，共两个 rank，共享一张 GPU
python tests/integration/rank_cuda_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --state-layout paged \
    --output /tmp/memt-paged-rank.json
```

上述分页集成分别通过 108 项批次张量对比、46 项 LRU 张量对比和双 rank 控制一致性/故障恢复验证。双 rank 使用 Gloo 元数据集合通信与真实 Memory CUDA 内核，未验证完整 SGLang TP 模型前向。Page / Segment 后续阶段见 §7.8。

---

## 11. 旧扁平模块对照

重构前 `runtime/` 是 60 个扁平文件；现在按职责归档。若你熟悉旧路径，可按此表迁移：

| 新位置 | 原模块 |
| --- | --- |
| `runtime/state/types.py` 等 21 个文件 | `state_types.py`、`state_versions.py`、`state_geometry.py`、`state_errors.py`、`state_slots.py`、`state_slot_guards.py`、`state_device.py`、`state_host.py`、`state_host_budget.py`、`state_host_transitions.py`、`state_copy.py`、`state_copy_validation.py`、`state_transitions.py`、`state_transfer.py`、`state_transfer_completion.py`、`state_transfer_ticket.py`、`state_storage.py`、`state_reclamation.py`、`state_registry.py`、`state_snapshot.py`、`snapshots.py` |
| `runtime/residency/manager.py` 等 7 个文件 | `residency.py`、`residency_config.py`、`residency_events.py`、`residency_migration.py`、`residency_pins.py`、`residency_policy.py`、`residency_types.py` |
| `runtime/rank/agreement.py` 等 5 个文件 | `rank_agreement.py`、`rank_control.py`、`rank_forward.py`、`rank_publish.py`、`rank_recovery.py` |
| `runtime/session/worker_sessions.py` 等 4 个文件 | `worker_sessions.py`、`prepared.py`、`plan.py`、`kv.py` |
| `runtime/execution/executor.py` 等 11 个文件 | `executor.py`、`decode_graph.py`、`decode_overlap.py`、`prefill_graph.py`、`flash_prefill.py`、`memory_graph.py`、`graph_ownership.py`、`graph_stats.py`、`query_chunks.py`、`query_coalescing.py`、`stable_c4.py` |
| `runtime/server/service.py` 等 8 个文件 | `service.py`、`control.py`、`http.py`、`hooks.py`、`sse.py`、`admission.py`、`state_runtime_factory.py`、`state_shutdown.py` |
| `runtime/config.py`、`runtime/features.py` | 保持原名 |

对外入口 `memt_stack.inference.launch`、`memt_stack.inference.client`、`memt_stack.inference.protocol` 未改变。
