# MemT 会话状态流转 — 现状实现

> 定位：本文说明**当前代码实际怎么跑**，不是目标设计。目标架构见
> [MULTIUSER_STATE_BACKEND_DESIGN_zh.md](MULTIUSER_STATE_BACKEND_DESIGN_zh.md)，
> 三部分代码梳理见 [RSI_THREE_PART_ARCHITECTURE_zh.md](RSI_THREE_PART_ARCHITECTURE_zh.md)。
>
> 覆盖范围：`memt-stack` 单发行版中的会话创建、查询、提交、驱逐、恢复、
> 增量续传，以及 `make dev-up` 的启动链路。

## 1. 全景

```mermaid
flowchart LR
    C["实验脚本 / 客户端"] -->|"/memt/control<br/>/generate"| S["SessionService<br/>（tokenizer 进程）"]
    S -->|"控制通道<br/>GetInternalStateReq.rid"| W["WorkerControl<br/>（scheduler 进程）"]
    W --> WS["WorkerSessions<br/>会话 / 事务 / 请求"]
    W --> SR["StateRegistry<br/>StateHandle / 版本 / 回收"]
    W --> KV["原生 StreamingSession<br/>KV / Mamba"]
    W --> D[("状态目录<br/>safetensors + kv + continuation")]
    S --> D
```

一次会话同时存在于三处，各自职责不同：

| 位置 | 保存什么 | 生命周期 |
|---|---|---|
| `SessionService` 镜像（tokenizer 进程） | 租约、epoch、`context_ids`、`context_digest`、`kv_primed`、`retain_kv` | 请求准入与续传校验；`evict`/`close` 后删除 |
| `WorkerSessions`（scheduler 进程） | 逻辑会话到 `StateHandle` 的映射、事务、在途请求、LRU 顺序 | 真正占用 GPU/Host 状态槽 |
| 原生 `StreamingSession` | 该会话的 committed KV 行 / Mamba 状态 | 仅 `retain_kv` 会话；驱逐时换出或关闭 |
| 状态目录 | memory 快照、KV 副本、续传前缀 sidecar | 跨驱逐、跨进程重启 |

`StateRegistry` 是逻辑状态层：`StateHandle` 不直接等于 GPU 槽，物理槽由
`StatePool` 分配，导出/导入通过 `state/snapshot.py` 适配。

## 2. 启动链路

### 2.1 `make dev-up`

```text
make dev-up
  → scripts/dev-up.sh start
      → 选择 venv（默认 ../.venv-memt）
      → 组装 launch 参数 + 环境变量
      → setsid python -m memt_stack.inference.launch …
      → 写 <state-dir>/dev-server.pid
      → 轮询 /health 与 /memt/capabilities
```

其他子命令：`make dev-down`、`make dev-restart`、`make dev-status`、`make dev-logs`。
脚本默认不删除状态目录，快照、KV 副本和 continuation sidecar 会跨重启保留。

### 2.2 默认参数（30362）

| 类别 | 参数 |
|---|---|
| 模型 | `../models/MemT-Qwen3.5-0.8B-Initial` |
| 端口 / 主机 | `30362` / `127.0.0.1` |
| 状态目录 | `/tmp/memt-dev-state` |
| 并行 | `--tp-size 1 --ep 1 --dp-size 1` |
| 容量 | `--max-sessions-per-rank 4 --max-inflight-commits-per-rank 2` |
| token 预算 | `--min-kv-tokens 2048 --max-total-tokens 65536 --max-running-requests 5 --max-prefill-tokens 4096 --context-length 8192` |
| 显存 / 精度 | `--mem-fraction-static 0.3 --dtype bfloat16` |
| 后端 | `--attention-backend triton --linear-attn-backend triton --sampling-backend pytorch --moe-runner-backend triton --mamba-ssm-dtype float32` |
| 会话 | `--enable-streaming-session --stream-interval 1` |
| 其他 | `--state-layout paged --random-seed 42 --disable-custom-all-reduce` |

关键区分：

- `--state-layout paged` 是**记忆状态的内存布局**（paged / contiguous），不是快照后端。
- 快照后端由环境变量 `MEMT_STATE_BACKEND` 选择：默认 `file`（safetensors）；
  设为 `memt_stack.matrix_memory` 会额外写 per-rank 崩溃安全副本。
- 运行时依赖 `.sglang-native-e28-hicache-graphs/patched/python`，启动脚本把它加入
  `PYTHONPATH`；不要用 `third_party/sglang` 源码树替换。

可覆盖项：`DEV_PORT`、`DEV_MODEL`、`DEV_STATE_DIR`、`DEV_GPUS`、
`DEV_STATE_BACKEND`、`DEV_MAX_SESSIONS`、`DEV_COMMITS`、`DEV_CONTEXT`、
`DEV_MEM_FRACTION`、`DEV_EXTRA_ARGS` 等。

### 2.3 状态目录布局

```text
<state-dir>/
├── logs/dev-server.log
├── dev-server.pid
├── <session>.safetensors                  # memory 快照
├── continuation/<session>.json            # 已确认 token 前缀（BLAKE2b-128）
├── kv/rank-<r>/<session>.kv               # committed KV 行副本
├── kv/rank-<r>/<session>.dropped          # KV 被策略/上限丢弃的标记
└── memt_stack.matrix_memory/rank-<r>/…    # 仅 matrix 后端
```

KV 文件名刻意不以 `.safetensors` 结尾，避免被快照枚举误认。

## 3. 核心数据结构

### 3.1 服务侧 `Session`

```text
rank, incarnation, token/expires, busy, uncertain
retain_kv, memory_read
context_ids, context_digest, kv_primed
pending_input, active_query, active_internal
```

- `context_ids`：服务端认为客户端已确认的完整 token 历史。
- `context_digest`：`context_ids` 的滚动摘要，增量续传时 O(新 token) 校验。
- `kv_primed`：原生会话当前是否真的持有 `context_ids` 对应的 KV。
  新建/恢复后为 `False`，首次成功查询后为 `True`。

### 3.2 工作侧

- `WorkerSessions.sessions[session] -> StateHandle`
- `transactions[session] -> Transaction(candidate, receipts, state)`
- `requests[rid] -> PreparedRequest`
- `access_order`：LRU 顺序，供容量驱逐选 victim
- `StateRegistry.records[handle]`：`has_memory`、内容版本、GPU/Host 槽

## 4. 主要流程

### 4.1 create

```mermaid
sequenceDiagram
    participant C as Client
    participant S as SessionService
    participant W as WorkerControl
    participant R as StateRegistry
    participant K as StreamingSession
    C->>S: create(session, retain_kv)
    S->>S: 选 rank；构造 protect（busy/有租约）
    S->>W: create(session, source?, retain_kv, protect)
    loop 最多 3 次
        W->>W: WorkerSessions.create
        alt 会话槽已满
            W->>W: 选 LRU 空闲且不在 protect 的 victim
            W->>R: export victim memory
            W->>K: 换出/丢弃 victim KV
            W->>W: reset(victim, close=True)
        end
    end
    opt retain_kv
        W->>K: open_kv
    end
    opt source == None
        W->>R: import_state(<session>.safetensors)
    end
    opt source == None 且 retain_kv 且 KV 副本存在
        W->>K: restore KV slot
    end
    W-->>S: restored / restored_kv / degraded / retain_kv
    S->>S: 恢复 continuation 前缀（primed=False）
    S-->>C: 200 + flags
```

返回标志：

| 字段 | 含义 |
|---|---|
| `restored` | 找到并成功导入 memory 快照 |
| `restored_kv` | KV 副本成功装回原生会话 |
| `degraded` | 有 memory 快照，但 KV 被策略/上限丢弃，已关闭原生 KV |
| `retain_kv` | 降级后的**有效** KV 保留状态 |

驱逐 victim 后会由服务端同步：写 continuation sidecar、删除服务镜像。

### 4.2 查询：全量历史 vs 增量续传

客户端有两种写法。

**全量历史**（兼容旧客户端）：

```text
input_ids = 已确认前缀 + 新 token
```

服务端检查 `ids[:len(context_ids)] == context_ids`，然后：

- `kv_primed=True`：只把新 token 转发给 SGLang。
- `kv_primed=False`（新建/恢复后首轮）：把完整历史转发，让原生位置和恢复的 KV 对齐。

**增量续传**：

```json
{
  "memt_append": {
    "context_len": 2048,
    "prefix_hash": "<PrefixDigest(history).hexdigest()>"
  }
}
```

`PrefixDigest` 是 BLAKE2b-128，对 token id 采用 little-endian `uint32` 编码，支持
滚动 `update()`。服务端校验长度和摘要，不匹配返回：

```text
Continuation prefix mismatch; resend the full acknowledged history
```

匹配后重建 `full = context_ids + 新 token`：

- `kv_primed=True`：只转发新 token；
- 否则转发完整 `full`（SGLang 用恢复的 KV 作为前缀缓存，只计算尾部）。

成功后服务端执行：

```text
context_ids = pending_input + output
context_digest = PrefixDigest(context_ids)
kv_primed = retain_kv
```

### 4.3 commit / publish

```text
begin(session, lease, transaction)
  → 创建候选 StateHandle
generate(rid=memt|session|commit:N|nonce, input_ids=历史)
  → 候选状态写入
publish(session, lease, transaction)
  → 候选切换为 Published
  → 原生 KV reset（如果有）
  → 服务端清空 context_ids / digest / kv_primed
```

发布后，会话继续依赖 memory 状态；`memory_read` 控制后续前向是否读取记忆。
`publish` 是两阶段发布，失败可以 abort 候选。

### 4.4 显式 evict

```mermaid
sequenceDiagram
    participant C as Client
    participant S as SessionService
    participant W as WorkerControl
    participant D as Disk
    C->>S: control evict(session)
    S->>S: 确认已知且不 busy
    S->>W: evict
    W->>W: 检查无在途请求、无事务
    W->>D: <session>.safetensors（rank 0，overwrite）
    W->>D: swap_out KV（超过上限则写 .dropped）
    W->>W: close KV；reset(close=True)
    S->>D: continuation/<session>.json
    S->>S: 删除服务镜像
    S-->>C: {evicted, has_memory, remaining}
```

`evict` 不需要租约，是管理动作；但 worker 仍拒绝 busy 会话。

### 4.5 容量自动驱逐

`WorkerSessions.create` 发现会话槽已满时抛 `CapacityError`。
`WorkerControl._create` 最多重试 3 次：

1. 从 `access_order` 选择最久未使用的空闲会话；
2. 排除服务端传来的 `protect`（busy 或仍持租约）；
3. 按 4.4 的持久化步骤驱逐；
4. 重试 create。

服务端在容量满时不再直接返回 429，而是选择负载最低的 rank 交给 worker 驱逐。
因此 `max_sessions_per_rank` 表示**常驻工作集**，不是硬性拒载上限。

注意：这里只处理“会话槽”耗尽；GPU 状态池本身耗尽（页/槽预算）仍会向上返回错误。

### 4.6 恢复

create 时按 session id 查找：

- `<session>.safetensors` 存在且通过 identity/形状/内容校验 → `restored=True`；
- 快照缺失、损坏、identity 不匹配 → 当作 cache miss，不阻断 create；
- KV 副本存在且当前部署可换入 → `restored_kv=True`；
- 存在 `.dropped` 标记 → 关闭原生 KV，`degraded=True`；
- continuation sidecar 存在 → 恢复 `context_ids`，但 `kv_primed=False`。

服务端只有 `restored` 或 `restored_kv` 为真时才加载 sidecar，避免旧前缀污染全新会话。

### 4.7 reset / close

| 动作 | worker | service |
|---|---|---|
| `reset` | 记忆状态清零；保留 KV 时 `kv_reset` | 清空 `context_ids/digest/primed`，删 continuation |
| `close` | 关闭 KV，`reset(close=True)` 释放状态 | 删除镜像与 continuation |

## 5. 一致性、租约与失败语义

- **epoch**：服务重启后 epoch 变化，旧客户端必须重新 create。
- **incarnation**：每次 create 生成新 incarnation；旧 incarnation 的恢复请求会报
  `StaleSessionError`，防止把已 fence 的会话重新接回。
- **lease**：除 `create`、`acquire`、`inspect`、`cancel`、`evict` 外，控制动作都要求有效租约。
- **busy**：一个会话同一时刻只允许一个占用租约的操作。
- **uncertain**：控制通道传输失败时标记，后续需要 `recover`/fence 才能复用。
- **prefix mismatch**：增量续传校验失败即 409；实验脚本会退化为一次全量重放。
- **KV 不支持**：paged 页大小不为 1、非可保存 dtype、hybrid GDN 等，KV 换出会失败并
  写 `.dropped`，恢复时降级为 memory-only。

## 6. 与实验脚本的契约

| 实验 | 依赖的流程 |
|---|---|
| E1 / E3 / P1 | 容量自动驱逐、`restored*` 标志 |
| E2 crossover | 显式 `evict`、读 `<state-dir>/<session>.safetensors` 与 `kv/rank-0/<session>.kv` 大小 |
| E4b recall | 每轮 `evict` + `create` 恢复 |
| E5 crash | kill 后重启、memory 快照恢复 |
| E6 storage | 每会话文件增长 |
| E8 trace | 每轮 `evict`，与 vanilla SGLang HiCache 对比 |
| `verify.py` | delta 续传、KV 恢复、memory-only、commit、重启恢复、KV skip 降级 |

`make verify` 会自己启动临时服务，执行上述 6 项检查，不需要手工起服务。

## 7. 已知限制（当前实现）

| 项 | 现状 |
|---|---|
| Qwen3.5 hybrid GDN | KV 不能按 token 换出，驱逐后只能 memory-only（`degraded=True`） |
| 驱逐策略 | 固定 LRU；`MEMT_EVICTION_POLICY` 尚未接线 |
| KV 写盘 | 始终同步写；`MEMT_KV_SYNC` 仅保留语义，异步 writer 未实现 |
| Host staging / prefetch | 未实现；`MEMT_PREFETCH_SESSIONS` 不生效 |
| 全局目录 / GC | 单节点按 session id 命名；跨节点控制面、TTL、全局 GC 属于目标设计 |
| 实验指标 | `evict.*` / `restore.kv*` 等计数与耗时尚未接入 `/memt/metrics`，E1/E3 的驱逐与恢复列目前会是 0 |
| OmniMemEval | 训练/评分依赖外部安装，缺失时相关测试跳过 |

## 8. 代码索引

| 主题 | 文件 |
|---|---|
| 协议 / 摘要 / 请求校验 | `memt-stack/src/memt_stack/inference/protocol/{continuation,requests}.py` |
| 服务侧租约与流程 | `memt-stack/src/memt_stack/inference/runtime/server/service.py` |
| 控制通道与 worker 动作 | `memt-stack/src/memt_stack/inference/runtime/server/control.py` |
| 会话 / 事务 / LRU | `memt-stack/src/memt_stack/inference/runtime/session/worker_sessions.py` |
| KV 换出与恢复 | `memt-stack/src/memt_stack/inference/runtime/session/session_kv.py` |
| 续传前缀 sidecar | `memt-stack/src/memt_stack/inference/runtime/session/continuation.py` |
| 记忆快照导入导出 | `memt-stack/src/memt_stack/inference/runtime/state/snapshot.py` |
| 启动 / dev-up | `memt-stack/src/memt_stack/inference/launch.py`、`memt-stack/scripts/dev-up.sh` |
| 观测看板 | `memt-stack/src/memt_stack/dashboard/server.py` |
| 多用户控制面 | `memt-stack/src/memt_stack/state_service/` |
| 端到端检查 | `memt-stack/memt/inference/tools/experiments/verify.py` |
