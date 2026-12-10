# 多用户长期状态管理后端 — 目标架构与实施路线

> 定位：这是目标产品设计，不是现状说明。现状与三部分代码梳理见
> [RSI_THREE_PART_ARCHITECTURE_zh.md](RSI_THREE_PART_ARCHITECTURE_zh.md)。
> 本文所有"现有"结论来自当前代码；"目标"部分尚未实现。

## 1. 目标

把现在的 MemT 运行时能力，提升为一个**独立的多用户长期状态管理后端**：

- **多用户**：有明确的用户/租户身份、隔离、配额和公平调度，而不是靠客户端自报 session ID。
- **长期**：状态跨请求、跨会话、跨进程重启、跨节点保存；有版本、快照、TTL、归档和恢复。
- **后端**：对 MemT 和 SGLang 提供稳定的状态控制面与本机数据面，推理框架不感知存储细节。
- **可运营**：有目录、配额、审计、指标、故障恢复和容量管理。

最终链路：

```text
用户/应用 → 推理网关（SGLang + MemT 模型） → 状态 Agent（本机）
                                                   ↕
                                          状态服务（控制面）
                                             ├─ 元数据/目录 DB
                                             └─ 冷快照对象存储
```

### 已确认决策（2026-12-09）

| 决策 | 结论 | 对设计的影响 |
|---|---|---|
| P0 部署形态 | **同进程 Agent + 独立控制面** | Agent 作为 `memt_sglang` 内部模块，控制面独立进程；热路径不跨进程 |
| 存储选型 | **待定** | 控制面通过 Repository 接口访问目录；P0 用 SQLite 做参考实现，后续可替换 PostgreSQL / 对象存储 |
| 矩阵引擎 | **GMMR 作为可选后端** | 默认仍是 MemT 树内 `runtime/matrix`；GMMR 通过懒加载适配器接入，不做硬依赖 |

## 2. 关键约束：状态数据面必须在本机

MemT 的记忆状态在**每次前向、每个记忆层**都要读写。把状态字节放到远程服务、按 token 走网络，会直接破坏推理延迟和带宽预算。因此目标系统必须拆成两个面：

| 平面 | 位置 | 负责 | 不负责 |
|---|---|---|---|
| 控制面 | 独立服务 | 用户、会话、目录、版本、租约、配额、放置、快照索引、GC、审计 | 逐 token 的状态读写 |
| 数据面 | 推理节点本机（Agent） | GPU/Host 池、页/事务、驻留、换入换出、快照上传/下载 | 全局策略与跨用户仲裁 |

结论：**"状态后端"不是一个远程 KV 服务，而是"控制面服务 + 节点 Agent + 持久化目录"的组合。** 状态热数据留在推理节点，控制面只发命令和收元数据。

## 3. 目标架构

```mermaid
flowchart TB
    subgraph CLIENT["调用方"]
        APP["应用 / Agent"]
        GW["推理网关<br/>OpenAI 兼容 / MemT 原生"]
    end

    subgraph NODE["推理节点（可多个）"]
        SG["SGLang worker<br/>调度 / attention / kernel"]
        MT["MemT 模型运行时<br/>记忆层读写"]
        AG["状态 Agent<br/>GPU/Host 池 · 事务 · 驻留 · 快照"]
        SG <--> MT
        MT <-->|本机 RPC / 共享内存| AG
    end

    subgraph CTRL["状态服务（控制面）"]
        API["控制 API<br/>用户 / 会话 / 租约 / 配额"]
        CAT["目录与版本<br/>Session · Snapshot · Manifest"]
        PLC["放置与生命周期<br/>热/温/冷 · GC · 恢复"]
        OBS["指标 / 审计 / 告警"]
    end

    subgraph STORE["持久化"]
        DB[("目录 DB<br/>SQLite / PostgreSQL")]
        COLD[("冷快照<br/>本地盘 / S3 / MinIO")]
    end

    APP --> GW --> SG
    AG -->|心跳 · 容量 · 租约| API
    AG -->|快照索引 · 版本| CAT
    CAT --> DB
    AG -->|上传/下载| COLD
    PLC --> DB
    API --> OBS
```

### 3.1 组件职责

| 组件 | 职责 | 复用现有代码 |
|---|---|---|
| 状态服务（新） | 用户/租户、会话目录、版本与快照索引、租约与 fencing、配额策略、放置、GC/TTL、审计、聚合指标 | `SessionService` 的租约/epoch 语义、`TenantPool` 的配额模型、`metrics.py` |
| 状态 Agent（新包装，可先在 worker 内） | 本机 GPU/Host 池、页/事务、驻留、换入换出、快照导出/导入、容量上报、心跳 | `WorkerSessions`、`StateRegistry`、`residency/`、`matrix/`、`state/safetensors.py`、`rank/supervisor.py` |
| MemT 运行时 | 模型前向中的记忆读写；把状态绑定交给 Agent | `memt_sglang/models/`、`runtime/execution/` |
| SGLang | 模型执行、调度、KV；通过官方扩展点加载 MemT 模型 | 3 个补丁 + 模型注册 |
| GMMR | 本机矩阵存储引擎：页/段/事务/持久化/有界执行 | `gmmr/` 库 |
| gmmr_store | 冷快照的原子存储；可作为 Agent 的持久化后端 | `gmmr_store/` |
| 目录 DB（新） | 用户、会话、版本、快照、租约、审计的权威索引 | 无，新增 |

### 3.2 为什么 Agent 不直接并进状态服务

- 状态数据在 GPU/Host，服务进程拿不到；跨进程共享大张量成本高。
- 推理节点是横向扩展的单位；每节点一个 Agent 才能做本地准入和换入换出。
- 控制面可以无状态多副本；Agent 有本地状态，故障域更小。

## 4. 多用户模型

### 4.1 身份与命名空间

```text
Principal = user | service | admin
User      = 稳定身份（外部 ID 或内部 ID）
Session   = 属于某个 User，服务端生成或校验
Snapshot  = 属于某个 Session，带版本与内容哈希
```

- 鉴权：API key / JWT → Principal；禁止客户端随意指定其他用户的 session。
- 命名空间：session/snapshot ID 在用户内唯一；跨用户不可见。
- 模型身份：每个会话绑定 `model_identity`（模型、tokenizer、编码、格式），恢复时强校验。

### 4.2 配额维度

| 维度 | 说明 | 现有 |
|---|---|---|
| GPU 常驻字节 | 每用户同时驻留的热状态 | `TenantPool` 有 HBM 配额 |
| Host 字节 | 换出后的温状态 | 有 HOST 配额 |
| 快照字节/个数 | 冷数据与保留策略 | 无 |
| 并发请求/会话数 | 准入与公平 | 部分（`FairAdmission`） |
| 写入/提交速率 | 防止单用户刷事务 | 无 |
| 请求速率与突发 | 网关层限流 | 无 |

### 4.3 公平与隔离

- 每用户一个准入队列，按权重轮转 + 老化 + 有限借用；全局压力时按配额比例回收，**不跨用户淘汰热数据**。
- 现有 `FairAdmission` 已经是 per-tenant FIFO + 轮转 + 老化，`TenantPool` 已经是保留量 + 借用上限 + 按租户老化，方向正确；缺口是"租户"来自启动配置，且没有用户身份与动态策略。
- 隔离要求：会话所有权校验、快照目录隔离、指标按用户聚合、审计写入。

## 5. 长期状态生命周期

```text
ACTIVE（被租约占用，GPU 热）
  ↓ 空闲/容量压力
IDLE（仍驻留 GPU 或 Host）
  ↓ 换出
WARM（Host pageable / 本地 backing）
  ↓ 持久化
COLD（快照：本地盘 / 对象存储）
  ↓ 保留期结束
ARCHIVED / DELETED（可恢复窗口后删除）
```

关键规则：

1. **热路径无远程 I/O**：ACTIVE 状态的读写只在本机。
2. **换出按用户内代价排序**，全局压力按配额比例分摊；不使用全局 LRU 直接淘汰小用户热数据。
3. **快照是版本化对象**，写入临时文件 → fsync → 原子重命名 → 目录 DB 事务更新；内容哈希用于校验与幂等。
4. **恢复到首 token 前完成**：冷恢复是显式 prefetch，预热后才允许进入生成；服务端记录恢复耗时。
5. **保留策略**：按用户配置 TTL / 最大快照数 / 最大字节；GC 只删无引用且过期的快照。
6. **崩溃恢复**：以最后一次成功 publish 的版本为准；未确认事务按回执状态清理；旧 epoch 的租约全部作废。

## 6. API 设计

### 6.1 控制面（建议 `/v1`）

| 方法 | 路径 | 作用 |
|---|---|---|
| POST | `/v1/users` | 创建用户与配额 |
| GET/DELETE | `/v1/users/{uid}` | 查询/停用用户 |
| POST | `/v1/users/{uid}/sessions` | 创建会话，绑定模型身份 |
| GET/DELETE | `/v1/sessions/{sid}` | 查询/关闭会话 |
| POST | `/v1/sessions/{sid}/lease` | acquire / renew / release |
| POST | `/v1/sessions/{sid}/transactions` | begin / publish / abort |
| POST | `/v1/sessions/{sid}/snapshots` | export / import / list / prune |
| GET | `/v1/users/{uid}/usage` | 配额与用量 |
| GET | `/v1/admin/agents` | 节点容量、心跳、放置 |
| GET | `/v1/admin/stats` | 聚合指标与审计 |

### 6.2 数据面（节点本地，UDS/gRPC）

| 方法 | 作用 |
|---|---|
| `pin(session, version)` | 把状态准入 GPU，返回本地句柄与租约 |
| `unpin(handle)` | 释放本地 pin |
| `commit(session, transaction, pages)` | 本地写入并发布候选 |
| `prefetch(session, version)` | 冷恢复预热 |
| `evict(session, target_tier)` | 按策略换出 |
| `snapshot(session, version)` | 导出到冷存储 |
| `capacity()` | 本机池与队列水位 |

### 6.3 推理请求

两种入口共用同一套状态语义：

```json
{
  "model": "memt-nano",
  "user": "u-123",
  "metadata": {"session_id": "s-456", "enable_memory": true},
  "messages": [{"role": "user", "content": "..."}]
}
```

- OpenAI 兼容入口：`user` + `metadata.session_id` 由网关解析为会话；没有则新建。
- MemT 原生入口：沿用 `/memt/control` + `/generate`，但 `session` 必须属于已鉴权用户。
- 服务端在响应头返回 `x-state-version`、`x-state-tier`，便于调用方观测。

## 7. 一致性与故障模型

| 场景 | 规则 |
|---|---|
| 同一会话并发写 | 单写者租约 + epoch/incarnation；旧租约的写入被拒绝 |
| 控制面超时 | Agent 本地租约缓存继续服务已准入请求；新会话按策略失败关闭或降级 |
| Agent 崩溃 | epoch 递增；服务端撤销租约；从最后 published 版本恢复 |
| 控制面崩溃 | 已发租约在 TTL 内仍有效；恢复后按 DB 与 Agent 心跳对账 |
| 网络分区 | Agent 自 fencing；不能同时出现两个有效写者 |
| 快照上传中断 | 临时对象 + 内容哈希；未完成对象不进入目录 |
| 目录 DB 与快照不一致 | DB 是索引权威；启动时扫描孤儿对象并按策略回收或重建索引 |

核心原则：**租约是唯一写权限来源；发布是单点 CAS；快照是不可变对象。**

## 8. 现有代码映射与差距

| 目标能力 | 现有实现 | 缺口 |
|---|---|---|
| 用户身份 | 无；`session` 由客户端提供，服务端只做格式校验 | 用户/Principal、鉴权、所有权 |
| 多租户配额 | `TenantPool`：保留量、借用上限、按租户老化 | 启动静态配置；无动态策略、无快照/速率配额 |
| 公平调度 | `FairAdmission`：per-tenant FIFO + 轮转 + 老化 | 仅在配置了 `tenants` 时启用；无权重/优先级 |
| 会话/事务 | `SessionService` + `WorkerSessions` + 回执/epoch | 只服务单进程；控制面与数据面未分离 |
| 状态目录 | 无；快照是目录里的文件 | 目录 DB、版本链、按用户索引 |
| 快照 | `state/safetensors.py`：单文件、identity 校验 | 无 catalog、无 TTL/配额、无对象存储 |
| 冷存储 | `gmmr_store`：原子命名张量快照 | 适配的是 Gen1 接口；未接 Gen2 |
| 多节点 | `rank/` 只做 TP 组内协商 | 无跨节点放置、迁移、全局租约 |
| 恢复编排 | `rank/supervisor.py` 组恢复 | 无服务级恢复、无冷恢复 SLA |
| 指标 | 每 rank Prometheus；fair 队列指标 | 无按用户聚合、无服务 SLO |
| 存储引擎 | 树内 `runtime/matrix` + 可选 GMMR | 两套权威并存；需明确统一方向 |
| 独立服务 | 无；GMMR 明确不是 HTTP/RPC 服务 | 控制面服务、Agent 协议、SDK |

### 8.1 与 main 分支 U0–U3.5 的对应关系

上游 `main` 的 U0–U3.5 解决的是**单节点内的租户资源隔离、记账与执行授权**，与本设计的控制面/长期状态是不同层次，两者互补：

| 上游能力 | 实现位置 | 与本设计的衔接 |
|---|---|---|
| U1 存储预留与完成承诺 | `matrix_memory/storage/`、`matrix_memory/planning/completion.py` | P1 快照导出/恢复的节点侧容量保障 |
| U2 物理账本、服务积分、执行授权 | `inference/runtime/tenancy.py`、`inference/runtime/state_coordination.py` | 控制面配额在节点侧的实际执行；`TenantPool` 仍是唯一权益票据 |
| U3 协调执行窗口 | `inference/runtime/matrix/matrix_memory_window_provider.py`、`native_window_authority.py`、`native_dispatch.py` | Agent 的本地 pin/unpin 与 window 授权 |
| U3.3 串行多租户入口 | `inference/runtime/server/factory.py`、`runtime/config.py` | `coordinated_hbm_bytes` 等参数的 opt-in 部署形态，默认 embedded 不变 |
| U3.4 ready queue 公平 | `inference/runtime/server/fairness.py`、`session/worker_sessions.py` | 请求级公平次序，与 StateCoordinator 的资源授权职责分离 |

使用约束：`coordinated_native` 与 legacy resident/streaming pool 互斥，要求单 rank、`max_running_requests=1`、关闭 overlap/radix/CUDA graph；未显式配置 `coordinated_*` 预算时，原有执行路径不变。详细设计与验收记录见 [文档索引](README.md) 中的 `research/` 列表。

## 9. 分阶段路线

### P0 — 单节点多用户产品化（已定：同进程 Agent + 独立控制面）

**实施状态（2026-12-09）**

- 控制面 MVP 已落地：`memt-stack/src/memt_stack/state_service/`（FastAPI + SQLite），覆盖用户、会话、租约/epoch、事务发布、快照目录、配额、审计与用量查询；19 项测试通过。
- 同进程 Agent 已迁入推理包：`memt_sglang/runtime/state_agent.py`（控制面客户端 + `StateBackend` 协议 + `WorkerSessionsBackend`）。
- 已接线（`MEMT_STATE_MODE=service`，默认 `embedded` 不改变现有部署）：`SessionService` 创建/关闭会话、租约 acquire/renew/release、事务 begin/publish/abort 镜像到控制面；发布前先过控制面 CAS，失败则本地 abort Candidate；发布成功后经 worker 的 `state` 动作上报驻留字节。worker 侧 `WorkerControl` 已绑定 `WorkerSessionsBackend`，热路径仍全部本机执行。
- 控制面不可达：租约退化为本地租约，已准入会话的 query 继续；`begin/publish` 与新建会话失败关闭，避免目录版本漂移。控制面重启后的孤儿租约通过 `force` acquire 接管。端到端已用真实推理实例验证（双用户、配额、越权、宕机、重启）。

启动控制面：

```bash
cd /home/ustc1958/lxy/RSI/memt-stack
MEMT_STATE_API_KEYS='{"dev-admin":{"id":"dev","role":"admin"}}' \
  PYTHONPATH=src ../.venv-memt/bin/python3 -m memt_stack.state_service \
  --db /tmp/memt-state.db --host 127.0.0.1 --port 8098
```

或直接使用 `make state-service`（默认端口 8098，DB `/tmp/memt-state.db`）。

目标：不改推理热路径，把"客户端自报会话"提升为"有用户、有配额、有目录"的后端。

**1. 控制面服务 `memt-state-service`（独立进程）**

- 控制 API（HTTP/JSON 起步）：`/v1/users`、`/v1/users/{uid}/sessions`、`/v1/sessions/{sid}/lease`、`/v1/sessions/{sid}/transactions`、`/v1/sessions/{sid}/snapshots`、`/v1/users/{uid}/usage`。
- 存储抽象：`UserRepository` / `SessionRepository` / `LeaseRepository` / `SnapshotRepository`；P0 提供 SQLite 实现，接口不绑定具体数据库。
- 身份与鉴权：API key → Principal；会话所有权校验；拒绝跨用户访问。
- 租约：TTL + epoch/fencing token；发布走 CAS；旧 epoch 写入拒绝。
- 配额：沿用 `TenantPool` 的保留量/借用上限语义，策略从 DB 读取，而不是启动参数。
- 指标与审计：按用户聚合请求数、拒绝数、驻留字节、快照字节；关键操作写审计日志。

**2. 同进程 Agent（`memt_sglang.runtime.state_agent`）**

- 包装现有 `PagedStatePool`、`StateRegistry`、`WorkerSessions`、`residency`，暴露本地方法：`pin/unpin/commit/prefetch/evict/capacity`。
- 与控制面只交换元数据和命令，不传输状态张量；状态读写仍在本机完成。
- 心跳与容量上报；控制面不可达时，凭本地租约缓存继续服务已准入会话。
- 引擎接口：`NativeMatrixEngine`（默认，走树内 matrix）与 `GmmrEngine`（可选，懒加载 GMMR）。

**3. 集成方式**

- tokenizer 侧：`SessionService` 增加控制面客户端；`session` 必须属于已鉴权用户。
- worker 侧：`MemoryRuntime` 通过 Agent 绑定状态；热路径保持本地调用。
- 兼容开关：`MEMT_STATE_MODE=embedded|service`，默认 `embedded`，不改变现有部署。

**4. 出口标准**

- 两个用户并发时，配额、隔离、所有权校验全部生效。
- 控制面重启后目录与租约可恢复；Agent 对已准入请求不中断。
- 不安装 GMMR 时 P0 全部路径可用；安装后可跑通可选引擎测试。
- 用计数或 tracing 证明热路径没有新增网络调用。

### P1 — 长期持久化

**第一批实施状态（2026-12-09）**

- 节点侧快照自带内容身份：`safetensors.py` 在导出/导入时按层计算 `bytes` 与 SHA-256；导入可用目录里的哈希强校验，不用重读文件，重放副本也能得到同一哈希。
- 目录镜像：`MEMT_STATE_MODE=service` 下 `export` 成功后由 `SessionService` 调控制面 `POST /v1/sessions/{sid}/snapshots`（lease/version/tier/content_hash），失败关闭；控制面拒绝时由 worker 的 `snapshot_delete` 清掉未入目录的文件；409 且哈希一致时按幂等重试接受。
- 导入授权：`import` 前必须查到该会话的快照目录记录，控制面不可达或记录不存在即失败；节点按目录哈希校验后再写入 Candidate。失败的导入会同时回滚控制面与本地事务，避免下一次 `begin` 冲突。
- 生命周期：控制面快照支持 `ttl`/`expires_at`，新增单条查询与 `POST /v1/admin/prune`；清理只删除已过期、所属会话无活跃租约、且不是会话当前版本的快照。
- 已验证：真实 30363 实例上 export → reset → import → 首个 query 跑通；快照配额 429 生效且本地文件被清理；未入目录的导入被拒绝；导入返回的 `content_hash` 与目录一致。528 项推理测试与 26 项控制面测试全部通过。
- 重附着已补齐：`POST /v1/users/{uid}/sessions` 遇到已存在 session id 不再 409，而是校验 `user_id`/`model_identity` 后返回原记录（响应带 `attached: true`，仍为 201），且不占会话配额。存在未过期租约时默认 409；若租约 `holder` 等于请求的 `node_id`，按“同节点进程重启后的孤儿租约”放行，随后节点 acquire 走 force 接管并递增 epoch。节点侧 `_create` 依据 `attached` 决定本地建会话失败时是否删除目录记录，避免误删既有会话与快照。
- 跨重启验证：真实 30363 实例写入记忆并导出快照；SIGKILL 进程组后同端口、同 state-directory 重启；客户端以同一 session id + `state=<snapshot>` 重附着，控制面会话（epoch 1→4、version=3）与快照目录（哈希/字节不变）均保留，`session.attach` 审计落库，随后 import 成功并完成首个 query。控制面自身 SIGKILL 重启后同样可查回会话与快照并重附着。
- 尚未覆盖：快照随会话删除级联清理（`DELETE /v1/sessions` 会一并删除目录记录，跨会话迁移前需先导出）；目录 GC 删除后节点侧文件仍需 Agent 协议回收；跨节点放置/迁移未开始（P2）；`gmmr_store` 冷存储适配与恢复耗时指标留待后续。

- 把 `gmmr_store` 适配到 Gen2 快照接口，或定义新的冷存储抽象并迁移。
- 快照版本链、TTL、保留策略、GC、幂等上传。
- 冷恢复：prefetch → 校验 → 首 token；记录恢复耗时。
- 故障注入：Agent 崩溃、控制面崩溃、上传中断、目录与对象不一致。
- 出口标准：跨重启恢复正确；无跨用户泄漏；GC 不误删活跃版本。

### P2 — 多节点与全局调度

- 放置服务：user/session → node/rank；容量上报与再平衡。
- 跨节点租约、fencing、迁移；对象存储作为共享冷层。
- 全局公平：按用户权重/配额分摊压力，禁止跨用户热数据淘汰。
- 出口标准：两节点以上并发、迁移不丢版本、单节点故障可恢复。

### P3 — 生态接入

- OpenAI 兼容网关：`user` + `metadata.session_id` 自动建会话。
- 多模型身份与编码；客户端 SDK；管理 CLI；看板接入服务指标。
- 出口标准：标准 chat 请求可用；MemT 原生协议兼容；文档与示例完整。

## 10. 与单仓合并的衔接

P0 只新增一个包和一个模块，避免过早拆进程：

```text
packages/
├── memt-state-service/     # 新增：控制面（用户/会话/目录/租约/配额）
├── memt-sglang/
│   └── memt_sglang/runtime/state_agent.py   # 同进程 Agent（P0 先放包内）
├── gmmr/                   # 现有：可选矩阵引擎
└── gmmr-store/             # 现有：P1 再接冷存储
```

P2 需要跨节点时，再把 Agent 拆成独立包 `packages/memt-state-agent`。

依赖方向：

```text
memt-state-service → 只依赖自己的 DB/存储抽象，不导入推理包
memt-sglang       → gmmr（可选、懒加载）
state_agent       → memt-sglang runtime + 可选 gmmr
```

控制面与 Agent 之间只传命令和元数据（HTTP/JSON 或 UDS），状态张量不出节点。

## 11. 风险与非目标

**风险**

| 风险 | 说明 | 缓解 |
|---|---|---|
| 控制面进入热路径 | 每次前向都调服务会拖慢推理 | 严格分离：热路径只走本机 Agent |
| 冷恢复超时 | 大状态从对象存储拉回慢 | 预取、分级、恢复 SLA、提前失败 |
| 目录一致性 | DB 与快照/Agent 不一致 | DB 权威 + 孤儿扫描 + 幂等 |
| 双引擎冲突 | 树内 matrix 与 GMMR 两套权威 | 分阶段统一，明确唯一权威与开关 |
| Gen1/Gen2 分叉 | `gmmr_store` 适配旧接口 | P1 先移植或定义新抽象 |
| 安全 | 多用户越权、快照泄漏 | 鉴权、所有权校验、目录隔离、审计 |
| 许可证 | MemT PolyForm 非商业 + GMMR Apache-2.0 | 分包保留各自 LICENSE |

**非目标（当前阶段）**

- 不做逐 token 的远程状态服务。
- 不做通用数据库或通用 KV 服务。
- 不做多地域复制和跨集群容灾。
- 不要求 C++ Core；Python + GPU 路径优先。
- 不改变 MemT 的记忆数学与模型结构。

## 12. 决策记录

**已确认**

1. P0 采用 **同进程 Agent + 独立控制面**。
2. 存储选型待定，P0 用 Repository 接口隔离，SQLite 只作为参考实现。
3. **GMMR 作为可选后端**，默认仍走 MemT 树内 matrix。

**仍需在 P0 实施前定**

1. 控制面通信协议：HTTP/JSON 起步，还是一开始就用 gRPC。
2. 控制面进程与推理进程的部署关系：同机不同进程，还是允许跨机（P0 建议同机）。
3. 用户鉴权的首个实现：静态 API key 表，还是接现有身份系统。
4. 快照/冷存储的抽象边界：P1 再定，但 P0 的目录模型要预留 `tier` 与 `content_hash` 字段。
