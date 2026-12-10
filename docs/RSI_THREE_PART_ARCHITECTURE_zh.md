# RSI 工作区三部分设计梳理

> 范围：`/home/ustc1958/lxy/RSI` 下的 `MemT-1.0`、`gmmr-r6.4-unified-delivery`、`infra`。
> 依据：三个目录的 README/设计文档、模块目录、启动脚本与当前 git 状态。本文只做代码与文档梳理，不代表重新跑过测试或性能实验。

## 1. 结论先行

这三部分不是三个平行产品，而是同一条链路上的三层：

| 层 | 目录 | 角色 | 是否产品代码 |
|---|---|---|---|
| 应用/模型层 | `MemT-1.0` | MemT 模型的训练、评测、推理服务与客户端 | 是，当前研究主线 |
| 存储运行时层 | `gmmr-r6.4-unified-delivery` | 算法无关的矩阵记忆管理运行时（GMMR）研究交付 | 是，研究候选，不是正式发行版 |
| 基座/基线层 | `infra` | SGLang、MemT 原型、GMMR 主线等源码快照与参考基线 | 否，供对照、构建、打补丁 |

一句话链路：

```text
MemT 训练 → checkpoint → MemT 推理运行时（memt_sglang）
                              ├─ 默认使用树内 runtime/matrix 管理记忆状态
                              ├─ 可选外接 GMMR Runtime（gmmr-r6.4-unified-delivery）
                              └─ 跑在 SGLang 0.5.16 上（infra/sglang 为上游基线，运行时用打补丁的副本）
```

**最终产品形态不是这三个目录本身，而是一个多用户长期状态管理后端**：以独立控制面管理用户、会话、配额、版本和快照，以推理节点上的 Agent 管理本机 GPU/Host 状态，再把 MemT 的记忆语义和 SGLang 的执行能力接进来。目标架构、组件拆分和实施路线见
[MULTIUSER_STATE_BACKEND_DESIGN_zh.md](MULTIUSER_STATE_BACKEND_DESIGN_zh.md)。

本文后续内容回答的是：现有三部分各自是什么、如何耦合、合并到单仓时怎么拆包；它们是新系统的实现基础，不是最终边界。

---

## 2. 全局结构

```mermaid
flowchart TB
    subgraph APP["应用与模型层 · MemT-1.0"]
        TR["training/<br/>数据准备 · 训练 · 评测"]
        CKPT["BF16 checkpoint + tokenizer"]
        IN["inference/memt_sglang<br/>会话 · 事务 · 状态 · HTTP"]
        TR --> CKPT --> IN
    end

    subgraph RT["推理执行基座"]
        SG["SGLang 0.5.16<br/>调度器 / attention / kernel"]
        PT["3 个可选源码补丁<br/>decode-owners / stable-topk / dsv4-numerics"]
        SG --- PT
    end

    subgraph MEM["矩阵记忆管理"]
        MX["树内 runtime/matrix<br/>默认权威实现"]
        GM["GMMR 外部 Runtime<br/>可选 / reference 路径"]
    end

    subgraph BASE["infra · 基线快照"]
        BS["sglang 上游源码"]
        BM["MemT 原型基线"]
        BG["gmmr main 基线"]
    end

    IN --> SG
    IN --> MX
    IN -. opt-in .-> GM
    BASE -. 对照/构建/补丁来源 .-> RT
    BASE -. 对照 .-> APP
```

运行时实际导入顺序（由服务进程环境决定）：

```text
PYTHONPATH=/home/ustc1958/lxy/RSI/MemT-1.0/inference
          /home/ustc1958/lxy/RSI/.sglang-native-e28-hicache-graphs/patched/python
```

`infra/sglang` 与根目录 `sglang/` 是上游源码树（`0.0.0.dev1+gfdebc938f`）；真正生效的是
`.sglang-native-e28-hicache-graphs/patched/python` 下的 **0.5.16 可导入副本**。
两者不是同一构建产物，不能用源码树直接替换运行副本；`.venv-memt` 里的 0.5.16
同样被 PYTHONPATH 覆盖。

---

## 3. MemT-1.0：模型与应用层

### 3.1 目录职责

```text
MemT-1.0/
├── inference/            原生模型、服务端、客户端（核心）
├── training/             数据准备、训练、评测衔接
├── configs/              base / PersonaMem-v2 / LoCoMo / client_profiles
├── data/                 PersonaMem-v2、LoCoMo 数据集
├── run.sh                单卡训练+评测统一入口
└── TRAINING.md           实验流程说明
```

当前状态：分支 `integration/gmmr-r6.4-update`，HEAD `ad1973c`，工作树有约 29 个未提交改动。

### 3.2 推理运行时分层

`inference/memt_sglang/` 的分层是硬约束，低层不能导入高层：

```text
state → residency → session → execution → server
                  ↘      ↓         ↑
                    rank ─┴─────────┘   （横向协商，可被各层调用）

config.py / features.py：跨层共享
models/：模型家族适配，位于 runtime 之上
```

| 层 | 职责 | 关键文件 |
|---|---|---|
| `state/` | 逻辑状态身份、固定容量 GPU/Host 槽位、页池、拷贝、快照 | `types.py`、`slots.py`、`device.py`、`page_pool.py`、`paged.py`、`host.py`、`snapshot.py`、`safetensors.py` |
| `residency/` | 整次前向的 GPU 准入、pin、LRU、Host↔Device 迁移 | `manager.py`、`pins.py`、`migration.py` |
| `rank/` | 注意力 TP 组内的一致性协商、两阶段发布、恢复 | `agreement.py`、`publish.py`、`supervisor.py` |
| `session/` | 会话、事务、提交回执、逐次前向计划、原生 KV | `worker_sessions.py`、`plan.py`、`prepared.py`、`kv.py` |
| `execution/` | 一次前向内逐层执行记忆读写、CUDA Graph 实验 | `executor.py`、`memory_graph.py`、`decode_graph.py` |
| `server/` | HTTP、控制通道、SGLang 钩子、worker 装配 | `http.py`、`service.py`、`control.py`、`admission.py`、`hooks.py`、`factory.py` |
| `matrix/` | 通用矩阵记忆核心（页、版本、事务、执行、GMMR 桥接） | `contract.py`、`pages.py`、`page_table.py`、`transactions.py`、`execution.py`、`gmmr_backend.py` |

`models/` 通过 `SGLANG_EXTERNAL_MODEL_PACKAGE` 注册到 SGLang，按 Nano / Flash / Pro / Qwen2 / Qwen3.5 分别适配模型结构与记忆读写。

### 3.3 核心概念

| 概念 | 含义 |
|---|---|
| StateHandle | 逻辑记忆状态身份，与物理槽位解耦 |
| content_version | 逻辑内容版本，提交成功时推进 |
| session / incarnation | 一份独立记忆及会话代际，用于拒绝旧请求 |
| 事务（transaction） | 一组提交的边界；候选是私有写目标，不复制 published 内容 |
| 候选（candidate） | 首次写入前不占 GPU 槽；发布时只切换 Handle |
| lease / pin | 一次前向对 GPU 槽位的独占使用权，GPU 完成确认后才释放 |
| RID | `memt|<session>|<query|commit:N>|<nonce>`，普通 SGLang 请求不带该格式 |
| 快照 | memory-only safetensors，可导出已发布状态或事务候选 |

必须保持的不变量（详见 `inference/ARCHITECTURE_zh.md` §6）：

1. 一个 commit 必须在一次前向内完成，长度必须精确匹配。
2. Published 永远只读，Abort 必须能保留 Published。
3. 候选不预复制内容；未写入的候选不可发布。
4. 所有记忆层必须执行且只执行一次。
5. pin 只在完成事件确认后释放；失败写入只隔离 Candidate。
6. 纯元数据模块（`state/types.py` 等）不得导入 torch。

### 3.4 HTTP 与客户端

服务端接口：

| 接口 | 用途 |
|---|---|
| `GET /memt/capabilities` | 协议版本、epoch、chunk/prefill 上限、流格式 |
| `GET /memt/identity` | 模型与运行时身份 |
| `GET /memt/metrics` | Prometheus 指标（槽位、会话、转发、生命周期、HiCache 等） |
| `POST /memt/control` | create / acquire / release / begin / publish / abort / status / reset / close / kv_reset / export / import / memory_read / recover 等 |
| `POST /generate` | query 与 commit 数据面；query 流为 cumulative，原生流由启动参数决定 |

客户端 `client/` 提供 `NativeClient`（底层 HTTP、租约、事务）与 `MemTSession`（对话、历史提交、快照、工具调用），以及 `multiuser.py`/`users.py` 的多用户本地实验支持。

控制面生命周期：

```text
create → acquire lease → begin transaction → commit(s) → publish
                                   └──────── abort ────────┘
export / import 作用于已发布状态或事务候选
reset / close 在空闲会话上执行，close 同时退休原生 KV
```

数据面一次前向：

```text
executor.begin(batch)
  ├─ StepPlan.from_batch        批次 → token 行
  ├─ residency.acquire          工作集准入，获得 pin
  ├─ validate_advance           校验提交长度与事务令牌
  └─ 固定本次前向的不可变绑定
executor.run_layer(layer, ...)  每层恰好一次
executor.finish(success)
  ├─ 校验所有层已执行
  ├─ CUDA 事件确认写入完成
  ├─ advance / fail_write 回执
  └─ residency.release
```

### 3.5 树内 matrix 核心与 GMMR 的关系

`inference/memt_sglang/runtime/matrix/` 是 MemT 自己的通用矩阵实现，当前是默认权威：

- Contract：`contract.py`、`descriptor.py`、`plans.py`、`coverage.py`、`compatibility.py`
- 资源：`pages.py`（复用 `state/page_pool.PagePool`，有界 scratch）
- 版本：`page_table.py`、`segments.py`
- 事务：`transactions.py`（全量 / 局部 / 稀疏 / 追加 / 缩小）
- 执行：`execution.py`（`MatrixRuntime`、`MatrixStep`、`MatrixBatchBindings`）
- 桥接：`pool.py`、`resolution.py`、`reuse.py`
- 外部 GMMR：`gmmr_backend.py`、`gmmr_native_step.py`、`gmmr_head_plan.py`

关键边界：外部 GMMR 是 **opt-in**，`GMMRMemoryStatePool` 明确标注 `reference_only = True`，控制调用同步、参考张量在 GMMR DevicePool 之外；默认原生 MemT 路径不需要 GMMR。

### 3.6 训练侧

`training/memt_training/` 分 `data`、`models`、`train`、`pipeline`、`evaluation`、`serving`、`benchmarks`、`artifacts`。`run.sh` 串起：

```text
准备数据 → 训练前原生推理 → 训练记忆模块 → 训练后原生推理 → 公开评分 → 统一报告
```

默认实验是 Qwen3.5-0.8B 稠密骨干 + 六个全注意力层上的记忆参数（约 7237 万），冻结骨干，只训练记忆模块；这是监督 CE 适配，不是论文完整训练配方。

---

## 4. gmmr-r6.4-unified-delivery：通用矩阵记忆运行时

### 4.1 定位

GMMR（Generic Matrix Memory Runtime）是算法无关的矩阵状态管理与执行层：把逻辑矩阵/Page 语义与物理 Host/HBM 存储、不可变版本、事务、驻留和有界 GPU 执行分开。

当前目录不是 v2.0.1 正式主线，而是研究交付工作副本：

- 分支 `gmmr-core`，HEAD `fa4101d`（R6.6 文档提交）
- 代码验收基线为 `research/r6.4-unified-delivery` 的 `111232d`
- 工作树含 5 个未跟踪项：`RUN_GPU.md`、`local-runs/`、`memt-migration/`、`run_gpu_baseline.sh`、`test_results/`
- 文档明确：**研究候选，不是正式发行版**

### 4.2 包结构

```text
gmmr/
├── core/          Runtime、Descriptor、Transaction、Group、Snapshot、Manifest
├── storage/       DiskStore、Staging、Durability、MetadataStore
├── device/        DevicePool、DeviceLease、Event、Pinned Staging、Residency、Candidate
├── execution/     Sequential / Overlapped Streaming、Transfer、PageOutput Pipeline
├── planning/      Task、VABP、Update Compiler / Admission / Scheduler / Executor / Pipeline
├── adapters/      UpdateSpec、UpdateOperator、Reference Adapter、Conformance
└── errors.py / _internal.py / __main__.py / py.typed
```

### 4.3 R6.4 统一更新路径

```text
Adapter 描述 UpdateSpec / ReadRegion / 资源上限 / Kernel
        ↓
Update Compiler：生成 INHERIT / PRODUCE / MERGE / DROP 转换
        ↓
Snapshot 固定输入版本；UpdateAdmission 解析真实物理依赖
        ↓
FIFO / VABP / VE-VABP 共用候选流；串行或双槽执行
        ↓
DevicePool / DeviceLease / Event 管理有界资源
        ↓
StageReceipt 记录暂存；可选 COT 保留输出候选
        ↓
Transaction 发布新 Manifest；未变化页继承
        ↓
Adoption：可回退的物理优化
```

对外研究接口（实验性）：

- `Runtime.execute_update(handle, operator, sources=(), options=...)`
- `Transaction.stage_update(spec, policy, kernel, sources=(), coordinates=(), options=...)`
- `Runtime.retry_update_cleanup()`：只重试清理，不重放更新

### 4.4 交付包内三块内容

| 路径 | 内容 | 说明 |
|---|---|---|
| `gmmr/` + `tests/` + `docs/` | GMMR 库、测试、规范/验收/路线图 | 主体；README 记录 335 个用例 |
| `gmmr_store/` | 基于 GMMR group 的命名张量快照存储 | `index.json` 原子换根，单写者，目录带所有权 tag |
| `memt-migration/` | MemT 集成代码快照 | 独立 git 仓库，分支 `gmmr-memt`，HEAD `ad1973c`，与 MemT 主线同一集成提交 |

`gmmr_store` 的边界：一个 key 对应一个 GMMR group，每个张量一个 matrix；先写新 group 再原子换 `index.json`，崩溃不会留下悬空索引；同一目录只允许一个写者。

### 4.5 验收状态（R6.6 记录）

| 项 | 状态 |
|---|---|
| Python 包 / CLI / build / smoke | CI 成功 |
| CPU 回归（固定、增长、局部、稀疏、重布局） | 已有 |
| VABP / VE-VABP / 双槽 / Candidate adoption | 合流分支 CPU CI 成功 |
| 真实 CUDA A/B/C、跨版本驻留、双槽故障注入 | 待验收 |
| MemT 完整 Slot 数值、回滚、性能对照 | 待验收 |
| 性能优势 / 论文主张 | 未建立 |
| C++ Core / Bindings | 原始需求未完成，范围待确认 |

---

## 5. infra：基座与基线快照

### 5.1 定位

`infra` 不是产品代码，而是"可对照、可构建、可打补丁"的源码仓库集合。它与根目录的 `sglang/` 重复，属于环境整理后的基线副本。

| 子目录 | 身份 | 当前状态 |
|---|---|---|
| `infra/sglang` | 上游 SGLang 源码 | detached HEAD `fdebc93`（0.5.16 基线） |
| `infra/MemT-1.0` | MemT 原型基线（会话记忆管理、KV 换出/预取） | 分支 `main`，HEAD `37b9602` |
| `infra/gmmr` | GMMR v2.0.1 主线基线 | 分支 `master`，HEAD `ce17298` |
| `infra/trae-memory-backup` | 交接文档、边界说明、探针脚本备份 | 文档型 |

根目录 `sglang/` 与 `infra/sglang/` 在代码内容上一致；两者都是上游基线，不是服务实际导入的副本。

### 5.2 运行时真正使用的 SGLang

服务启动时 PYTHONPATH 优先指向：

```text
/home/ustc1958/lxy/RSI/.sglang-native-e28-hicache-graphs/patched/python
```

该目录是一份可导入的 SGLang 0.5.16 副本（与源码树不是同一构建）。需要图/数值能力的
运行按补丁清单在其上应用补丁，清单在 `MemT-1.0/inference/patches/manifest.json`：

| 补丁 | 作用 | 不装的影响 |
|---|---|---|
| `sglang-decode-owners.patch` | Flash memory decode graph 需要 capture ownership API | 启动拒绝该图 |
| `sglang-stable-topk.patch` | C4 稳定 top-k 选择策略 | 启动拒绝 stable top-k，原生 top-k 仍可用 |
| `sglang-dsv4-numerics.patch` | Flash 上的 strict 数值档 | strict 档不可用 |

三个补丁都基于 `fdebc938...`（0.5.16），可独立应用，应用前与 manifest 校验哈希。

### 5.3 infra 中的原型基线不要与主线混淆

`infra/MemT-1.0` 是更早的"会话记忆管理"原型，重点是把会话记忆快照与原生 KV 一起换出/恢复（代价感知淘汰、异步写盘、宿主暂存、保留策略）。它的交接说明在
`infra/trae-memory-backup/HANDOFF.md`。当前 `MemT-1.0` 主线已经演化到 GMMR R6.4 集成，两者不是同一份代码。

---

## 6. 三部分如何协作

### 6.1 启动与模型接入

```text
MemT-1.0/training 产出 checkpoint
        ↓
python -m memt_sglang.launch --model-path <ckpt> [运行时参数]
        ↓
launch.py 校验模型/配置，准备 SGLang ServerArgs
        ↓
SGLANG_EXTERNAL_MODEL_PACKAGE → models/registry 中的 EntryClass
        ↓
模型类解析（两种实现，见下）
        ↓
SGLang 0.5.16（实际为 patched 副本）启动 worker
```

模型类解析在当前两套代码里并不一致：

| 代码 | 做法 | 评价 |
|---|---|---|
| `infra/MemT-1.0`（原型基线） | 把架构名合并进 `--json-model-override-args`，删除 `install_model_loader()` | 只用官方扩展点，无内部函数依赖 |
| `MemT-1.0`（当前集成主线） | 仍保留 `install_model_loader()`，在浅拷贝上改写 `architectures` 后调用 SGLang 原函数 | 绑定 SGLang 0.5.16 内部签名，升级需重验 |

即：`infra/trae-memory-backup/MEMT_SGLANG_BOUNDARY.md` 记录的"方案 A 已落地"发生在原型基线上；
当前 `integration/gmmr-r6.4-update` 尚未迁移该改动，属于待办项。

### 6.2 请求路径

```text
客户端（NativeClient / MemTSession）
   │  POST /memt/control + POST /generate
   ▼
tokenizer 侧 SessionService       会话、租约、epoch、事务编排（不持有张量）
   │  server/control.py 类型化控制通道
   ▼
worker 侧 MemoryRuntime
   ├─ StepPlan / Prepared            批次 → token 行、slot 绑定
   ├─ ResidencyManager               准入、pin、换入换出
   ├─ MatrixStep / MemTMatrixAdapter 逻辑页 → 物理页地址表
   ├─ state/ + matrix/               页、版本、候选、发布
   └─ models/                        各模型层内记忆读写 kernel
```

### 6.3 存储与快照路径

| 场景 | 路径 |
|---|---|
| 默认记忆状态管理 | 树内 `runtime/matrix/` + `state/`（代码默认 `state_layout=paged`） |
| 外接 GMMR 参考运行时 | `runtime/matrix/gmmr_backend.py`，opt-in、同步、reference-only |
| GMMR 候选/采纳研究 | R4 VABP、R7.6 Candidate Adoption（集成分支，CUDA 待验收） |
| MemT 快照 | memory-only safetensors（`state/safetensors.py`） |
| 命名张量快照 | `gmmr_store`：key → GMMR group，原子 `index.json` |

### 6.4 观测

`/memt/metrics`（Prometheus）与 `/v1/loads` 提供会话、槽位、转发、生命周期、HiCache、队列等数据；`memt-stack/src/memt_stack/dashboard` 只读轮询这些接口，并可透明代理记录逐请求时间线，不修改推理运行时代码。

---

## 7. 深入：包、接口与耦合面

### 7.1 三个可安装单元

| 分发名 | 导入名 | 版本 | Python | 核心依赖 | 可选依赖 |
|---|---|---|---|---|---|
| `memt-sglang` | `memt_sglang` | 0.1.0 | >=3.11 | 无（核心不 import torch） | `server`：torch 2.11.0、safetensors、sglang 0.5.16、transformers 5.12.1、flashinfer、sglang-kernel；`client`：transformers |
| `gmmr` | `gmmr` | 2.0.1（动态） | >=3.10 | numpy>=1.24 | `cuda`：torch>=2.0；`dev`：pytest/ruff/build 等 |
| `gmmr-store` | `gmmr_store` | 0.1.0 | >=3.10 | gmmr>=2.0.1、numpy | 无 |

三个包目前都在各自目录里独立构建，`memt-sglang` 的 `pyproject.toml` **没有声明 gmmr 依赖**，GMMR 只通过 PYTHONPATH 或手动安装出现。这正是合并时可以保留的最小耦合面。

### 7.2 MemT 对 GMMR 的代码级依赖

全部为函数内懒加载，`import memt_sglang` 本身不需要 GMMR：

| 文件 | 导入的 GMMR 符号 | 用途 | API 级别 |
|---|---|---|---|
| `runtime/matrix/gmmr_backend.py` | `Runtime`、`MatrixDescriptor`、`LayoutDescriptor`、`Region`、`ObjectNotFound` | 把一个 slot 映射为 GMMR MemoryObject 的参考后端 | 根 API 稳定；错误类型稳定 |
| `runtime/matrix/gmmr_head_plan.py` | `execution.page_output_plan.ReadRegion/BoundSource/PageOutputPlan` | Head 对齐的完整输出 Page 计划 | 实验性 |
| `runtime/matrix/gmmr_native_step.py` | `execution.page_output_executor.execute_page_tile`、`execution.page_output_pipeline.execute_page_output_pipeline`、`adapters.UpdateSpec/ReadRegion/BoundSource/UpdateExecutionOptions` | 原生 Head 写入、双槽输出、动态更新 | 实验性 |
| `models/common/gmmr_forward.py` | `execution.compute_scope`、`execution.page_output_pipeline`、`planning.batch.tile_scratch.TileScratch` | 模型层计算范围与 scratch 预算 | 实验性 |
| `runtime/execution/executor.py` | `planning.live.live_pages.execute_live_page_pipeline`、`execution.compute_scope.ExternalCudaEnvelope` | VABP 活页执行、外部 CUDA envelope | 实验性 |

结论：

- 稳定依赖只有 `Runtime` / Descriptor / Region / 错误类型；其余都落在 GMMR 的 **experimental** 面（`page_output_*`、`planning`、`adapters.update`）。
- 合并时必须用 **精确提交或版本上限** 固定这些实验 API，并增加一条"导出的符号仍存在"的兼容哨兵测试。
- 反向依赖不存在：GMMR 不导入 MemT；`gmmr_store.adapters.memt` 连 `memt_sglang` 都不导入，只在注释里固定 `SNAPSHOT_FORMAT` 字符串。

### 7.3 两代 MemT 运行时

`infra/MemT-1.0` 不是当前主线的旧提交，而是另一条实现路线：

| 维度 | `infra/MemT-1.0`（Gen1 原型） | `MemT-1.0`（Gen2 集成主线） |
|---|---|---|
| 目标 | 会话记忆 + 原生 KV 的换出/恢复 | 分页记忆状态、事务、矩阵更新、GMMR 集成 |
| runtime 布局 | 扁平：`executor.py`、`state.py`、`snapshots.py`、`session_kv.py`、`worker_sessions.py` | 分层：`state/`、`residency/`、`session/`、`execution/`、`server/` + `matrix/` |
| 状态表示 | 整段 slot | `PagedStatePool` + 逻辑页/页表/事务 |
| 会话换出 | `swap_out`/`restore`、宿主暂存、代价感知淘汰、快照保留 | `session/kv.py` 只有 open/status/close/reset；无会话级换出/预取 |
| 快照后端 | `file` / `gmmr` 两种，`gmmr` 走 `gmmr_store.adapters.memt` | memory-only safetensors；未接 `gmmr_store` |
| 模型加载 | `--json-model-override-args`，已删除加载钩子 | 仍保留 `install_model_loader()` 钩子 |
| GMMR 矩阵 | 无树内 matrix 核心 | R1 参考后端、R2 Head 计划、R4 VABP、R7.6 Candidate Adoption |
| 规模 | 较早基线，handoff 记录 102 项测试通过 | 63 个测试文件；29 个未提交改动 |

这带来一个合并前的硬问题：**`gmmr_store` 的 MemT 适配器只对准 Gen1 的 `snapshots.py` 接口**（`backend="file"|"gmmr"`），而 Gen2 已换成 `state/safetensors.py`。合并时必须在两者中选一个：

- 方案 A：把 `gmmr_store` 适配器移植到 Gen2 的快照接口；
- 方案 B：把 `gmmr_store` 作为独立包保留，只在 Gen1 归档分支上保留集成测试。

不建议把 Gen1 代码一起并入主线，两套会话/快照语义会互相冲突。

### 7.4 稳定契约清单

| 契约 | 位置 | 合并时是否必须保持 |
|---|---|---|
| RID 格式 `memt-<session>-<query 或 commit:N>-<nonce>` | `protocol/` | 是，客户端与服务端共享 |
| control 动作集合 | `runtime/server/service.py` | 是 |
| 快照格式 `memt-memory-v1` | `protocol/`、`safetensors.py`、`gmmr_store.adapters.memt` | 是，三处必须一致 |
| `chunk_tokens` / `max_prefill_tokens` 能力字段 | `/memt/capabilities` | 是 |
| Prometheus 指标名 | `runtime/metrics.py` | 是，看板与实验脚本依赖 |
| GMMR 公开 API 冻结表 | `docs/api_surface_v2.0.txt` | 是，变更需评审 |
| SGLang 补丁基线 `fdebc938...` | `patches/manifest.json` | 是，升级需重录哈希 |

---

## 8. 合并到单一项目文件夹的方案

### 8.1 推荐形态：单仓多包（monorepo / multi-package）

不把三者压成一个 Python 包，而是保留三个可独立安装的包；目标产品还需要在此基础上新增控制面与 Agent 包（见 [多用户状态后端设计](MULTIUSER_STATE_BACKEND_DESIGN_zh.md) §10）：

```text
memt/                                  # 单仓根（建议以 MemT-1.0 为宿主仓库）
├── pyproject.toml                     # 工作区声明（uv workspace / 根元数据）
├── uv.lock                            # 统一锁定
├── packages/
│   ├── memt-sglang/                   # 由 inference/ 迁入
│   │   ├── pyproject.toml
│   │   ├── memt_sglang/
│   │   ├── tests/
│   │   └── patches/                   # 也可上移到根 patches/
│   ├── gmmr/                          # 保留发行名 gmmr，导入名不变
│   │   ├── pyproject.toml
│   │   ├── gmmr/
│   │   ├── tests/
│   │   └── docs/
│   └── gmmr-store/
│       ├── pyproject.toml
│       ├── gmmr_store/
│       └── tests/
├── training/
├── configs/
├── data/                              # .gitignore，只保留 manifest/hash
├── docs/                              # 跨包架构、验收、兼容表
├── scripts/
│   ├── setup_sglang.py                # 生成/校验打补丁运行时树
│   └── verify_env.py
├── tests/
│   └── integration/                   # 跨包 CPU 集成
├── benchmarks/                        # 结果 JSON，含 gmmr 的 local-runs 摘要
└── .gitignore
```

理由：

1. **导入名不变**（`memt_sglang`、`gmmr`、`gmmr_store`），迁移几乎不改业务代码。
2. **GMMR 仍可独立发布**，保持 Apache-2.0 与 API 冻结；MemT 只声明可选依赖。
3. **SGLang 不进仓**，继续用固定版本 + 补丁清单，避免 3.4 GiB 源码和编译产物。
4. **训练/推理同仓**，checkpoint 与运行时版本天然对齐。

### 8.2 依赖策略

```text
memt-sglang[server]  →  sglang==0.5.16（外部安装，运行时树由脚本生成）
memt-sglang[gmmr]    →  gmmr==<固定版本或提交>   （新增 optional extra）
gmmr                 →  numpy；[cuda] → torch
gmmr-store           →  gmmr>=2.0.1
```

约束：

- `memt_sglang` 核心路径不得新增对 `gmmr` 的顶层导入；保留现有的函数内懒加载。
- `gmmr` 不得反向导入 `memt_sglang`；用一条导入守卫测试锁住。
- `gmmr_store` 的 MemT 适配器继续保持不导入 MemT，只共享格式常量。
- 建立兼容表：`memt-sglang 0.1.x ↔ gmmr 2.0.1/R6.6 ↔ sglang 0.5.16 + patches`。

### 8.3 迁移映射

| 原路径 | 新路径 | 处理 |
|---|---|---|
| `MemT-1.0/inference/` | `packages/memt-sglang/` | 整体迁入，保留 tests 与 pyproject |
| `MemT-1.0/training/` | `training/` | 迁入，`run.sh` 改为调用已安装包 |
| `MemT-1.0/configs/`、`data/` | `configs/`、`data/` | 迁入；data 仅保留清单与哈希 |
| `gmmr-r6.4-unified-delivery/gmmr/` | `packages/gmmr/gmmr/` | 用带历史的导入方式迁移 |
| `gmmr-r6.4-unified-delivery/tests/` | `packages/gmmr/tests/` | 迁入 |
| `gmmr-r6.4-unified-delivery/docs/` | `packages/gmmr/docs/` | 规范/验收留在包内 |
| `gmmr-r6.4-unified-delivery/gmmr_store/` | `packages/gmmr-store/` | 迁入 |
| `gmmr-r6.4-unified-delivery/memt-migration/` | 不迁入 | 内容等于 `ad1973c` 快照，保留提交引用即可 |
| `infra/MemT-1.0/` | 不迁入 | Gen1 归档，只保留文档与标签 |
| `infra/gmmr/` | 不迁入 | 已被 `packages/gmmr` 取代 |
| `infra/sglang/`、`sglang/` | 不迁入 | 外部依赖；删除重复副本 |
| `.sglang-native-e28-hicache-graphs/` | 由脚本生成 | 不入库，记录 manifest 与生成命令 |

### 8.4 分阶段执行

**阶段 0：冻结**

- 提交或 stash `MemT-1.0` 的 29 个改动；给三个目录分别打 tag（如 `pre-monorepo-2026-12`）。
- 决定 `gmmr-r6.4-unified-delivery` 的未跟踪项：`memt-migration/`、`local-runs/`、`test_results/`、`RUN_GPU.md`、`run_gpu_baseline.sh`。
- 记录环境：Python 3.11.18、torch 2.11.0、sglang 0.5.16、补丁基线 `fdebc938`。

**阶段 1：建立单仓骨架**

- 以 `MemT-1.0` 为宿主仓库（保留其提交历史），新增 `packages/` 与根工作区配置。
- 先只迁入 `gmmr` 与 `gmmr_store`，保持 `memt-sglang` 原地，验证依赖图无环。

**阶段 2：迁入并保留历史**

- 推荐 `git filter-repo --to-subdirectory-filter packages/gmmr` 在 GMMR 克隆上重写后合入；或 `git subtree add --prefix packages/gmmr <remote> <tag>`。
- 将 `inference/` 移到 `packages/memt-sglang/`，修正 `run.sh`、`pyproject.toml` 的 `pythonpath` 与文档路径。
- 每个包保留自己的 ruff/pytest 配置（MemT 行宽 88、GMMR 行宽 100，不强合并）。

**阶段 3：去重与归档**

- 删除根 `sglang/` 与 `infra/sglang/`；新增 `scripts/setup_sglang.py` 负责 checkout + 打补丁 + 哈希校验。
- Gen1 能力（会话换出、预取、保留策略）整理成 `docs/architecture/gen1-session-eviction.md`，代码留在归档分支。
- 删除 `memt-migration/`；README 记录对应提交 `ad1973c`。
- GMMR 的运行结果目录迁到 `benchmarks/results/` 并 gitignore。

**阶段 4：接线与验收**

- 新增 `tests/integration/`：验证 `memt_sglang` 在无 GMMR 时可导入并可跑最小 fake-pool 路径；装上 GMMR 后跑矩阵/GMMR 用例。
- 若需要 `gmmr_store`：把适配器从 Gen1 的 `snapshots.py` 接到 Gen2 的 `state/safetensors.py`，并补 CPU 回归；否则在文档中明确它只服务归档分支。
- 增加 GMMR 实验 API 的导入哨兵，升级时提前失败。

**阶段 5：发布口径**

- 根 README 只做导航；三个包各自 README、CHANGELOG、LICENSE。
- 建立版本兼容表与升级检查清单；GMMR 正式合并/发版仍需负责人授权。

### 8.5 合并后的验收矩阵

| 检查 | 建议命令 | 通过标准 |
|---|---|---|
| GMMR 独立单测 | `cd packages/gmmr && python -m pytest -q tests` | 全绿 |
| GMMR CLI 冒烟 | `python -m gmmr --device cpu` | 正常退出 |
| MemT 无 GMMR 导入 | 干净环境 `python -c "import memt_sglang"` | 不抛 ImportError |
| MemT 单测 | `python -m pytest packages/memt-sglang/tests -q` | 全绿（CPU） |
| gmmr_store 单测 | `python -m pytest packages/gmmr-store/tests -q` | 全绿 |
| 跨包集成 | `python -m pytest tests/integration -q` | 全绿 |
| 构建 | 每包 `python -m build` + 安装 wheel | 三个 wheel 互不隐式依赖 |
| SGLang 环境 | `python scripts/setup_sglang.py --check` | 版本/哈希匹配 |
| 文档 | 根 README + 兼容表 | 路径与命令可执行 |

### 8.6 主要风险

| 风险 | 影响 | 处理 |
|---|---|---|
| 未提交改动在迁移中丢失 | 主线实验代码丢失 | 阶段 0 强制提交/tag |
| 历史断裂 | 无法追溯 GMMR 研究提交 | filter-repo/subtree 保留历史 |
| 实验 API 漂移 | MemT 启动/测试突然失败 | 固定提交 + 导入哨兵 |
| Gen1/Gen2 语义冲突 | 两套会话/快照逻辑并存 | 只归档 Gen1，不合并代码 |
| 许可证混合 | 合规风险 | 每包独立 LICENSE + SPDX；不重许可 |
| Python 版本不一致 | workspace 安装失败 | 根 requires-python >=3.11；GMMR 包自身仍可 3.10 |
| SGLang 副本不可复现 | 运行时与源码漂移 | 脚本生成 + manifest 哈希 |
| 仓库体积膨胀 | 克隆/CI 变慢 | 数据、模型、结果、SGLang 源码全部出仓 |

### 8.7 明确不建议的做法

1. 不把 GMMR 压平进 `memt_sglang.gmmr`：会破坏 GMMR 独立发行、API 冻结和 Apache-2.0 边界。
2. 不把 SGLang 源码或 3.4 GiB 的 `infra` 整体放进单仓。
3. 不把 Gen1 代码直接合并到 Gen2；只保留文档与标签。
4. 不在同一包内保留两套矩阵管理实现而不声明权威路径。

---

## 9. 设计边界与依赖方向

1. **GMMR 不进 SGLang**：GMMR 与 SGLang 同进程运行，但不使用其 forward/kernel/scheduler；反向依赖会破坏存储后端可替换性。
2. **树内 matrix 核心不导入 models**：有单测强制；`state/types.py`、`versions.py`、`geometry.py`、`transitions.py` 不依赖 torch。
3. **低层不导入高层**：`state` 不知道 `residency`，`residency` 不知道 HTTP。
4. **外部 GMMR 是可选后端**：默认原生 MemT 路径零 GMMR 依赖；参考路径明确标记为同步、非 GPU 执行器。
5. **infra 只做基线**：运行时只通过 PYTHONPATH 使用打补丁副本；`infra/sglang`、`infra/gmmr`、`infra/MemT-1.0` 不直接被产品进程导入。
6. **补丁可审计**：三个 SGLang 补丁独立成文件、带哈希清单，应用前校验；后续应转为 fork 上的可审查提交。

---

## 10. 当前状态与风险

| 项 | 现状 | 风险/待办 |
|---|---|---|
| MemT 推理主线 | `integration/gmmr-r6.4-update` @ `ad1973c`，29 个未提交改动 | 改动未归档，需区分实验件与交付件 |
| 模型加载钩子 | 主线仍用 `install_model_loader()` 改 SGLang 内部函数；原型基线已改为 `--json-model-override-args` | 主线未迁移，升级 SGLang 前必须重验 |
| GMMR 交付目录 | `gmmr-core` @ `fa4101d`，含未跟踪的 `memt-migration/`、结果目录 | 研究候选，不是发行版；未跟踪内容需明确归属 |
| GMMR 验收 | R6.6 记录 CPU CI 成功 | 真实 CUDA A/B/C、双槽故障、性能对照未完成 |
| MemT × GMMR R7.6 | 代码与 CPU 用例已加 | CUDA 数值等价、H2D 节省、失败回滚待验收 |
| 外部 GMMR 后端 | 仅 reference/synchronous 路径 | 不能当作生产 GPU 执行路径 |
| SGLang 补丁 | 补丁文件 + manifest | 与上游版本绑定 0.5.16，升级需重验 |
| 文档口径 | README 参数表写 `contiguous` 默认，`config.py` 实际默认 `paged` | 交付前统一文档表述 |
| infra 基线 | 多份源码快照 | `infra/MemT-1.0` 是旧原型，避免误用；根 `sglang/` 与 `infra/sglang/` 重复 |
| C++ Core | 未实现 | 若仍在 V1 交付范围，需负责人冻结或补齐 |

---

## 11. 阅读入口

| 主题 | 文件 |
|---|---|
| MemT 运行时架构与不变量 | `MemT-1.0/inference/ARCHITECTURE_zh.md` |
| MemT 启动参数、HTTP、客户端 | `MemT-1.0/inference/README_zh.md` |
| MemT 训练与评测流程 | `MemT-1.0/TRAINING.md`、`MemT-1.0/run.sh` |
| MemT 与 SGLang/GMMR 边界 | `infra/trae-memory-backup/MEMT_SGLANG_BOUNDARY.md` |
| GMMR 快速开始与能力 | `gmmr-r6.4-unified-delivery/README.md` |
| GMMR 运行时设计 | `gmmr-r6.4-unified-delivery/docs/runtime-design.md` |
| GMMR R6.4 合流记录 | `gmmr-r6.4-unified-delivery/docs/design/R6.4_Unified_Delivery_CN.md` |
| GMMR R6.6 验收状态 | `gmmr-r6.4-unified-delivery/docs/design/R6.6_Delivery_Candidate_CN.md` |
| MemT × GMMR R7.6 | `MemT-1.0/inference/GMMR_R7_6_CANDIDATE_ADOPTION.md` |
| 早期会话换出原型 | `infra/trae-memory-backup/HANDOFF.md` |
| SGLang 补丁清单 | `MemT-1.0/inference/patches/manifest.json` |

---

## 12. 附：目录速查

```text
/home/ustc1958/lxy/RSI
├── memt-stack/                      统一单发行版
│   ├── src/memt_stack/              matrix_memory / snapshot_store / inference / training
│   ├── src/memt_stack/dashboard/    只读观测面板
│   ├── src/memt_stack/state_service/多用户状态控制面（P0）
│   ├── memt/inference/tools/        实验脚本（E1-E8 / P1 / verify）
│   ├── scripts/dev-up.sh            本地开发启动
│   └── docs/                        架构、设计、流程文档
├── models/                          预训练/实验权重
├── .sglang-native-e28-hicache-graphs/patched/python/   运行时实际使用的补丁树
├── .venv-memt/                      Python 3.11 环境（SGLang 0.5.16）
├── sglang/                          上游 0.5.16 源码副本
└── 备份/                            历史基线与早期原型
```
