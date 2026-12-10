# MemT 文档索引

本目录随 `memt-stack` 统一发行版维护，集中存放架构、设计与运行时流程文档。
原先散落在工作区根目录的 `*_zh.md` 已归档到这里。

| 文档 | 内容 |
|---|---|
| [RSI_THREE_PART_ARCHITECTURE_zh.md](RSI_THREE_PART_ARCHITECTURE_zh.md) | 工作区三部分（模型/运行时、矩阵存储、基线）的结构、接口与合并方案 |
| [MULTIUSER_STATE_BACKEND_DESIGN_zh.md](MULTIUSER_STATE_BACKEND_DESIGN_zh.md) | 多用户长期状态后端的目标架构、控制面/数据面边界与分阶段路线 |
| [MEMT_SESSION_STATE_FLOW_zh.md](MEMT_SESSION_STATE_FLOW_zh.md) | **当前实现**的会话状态流转：create、查询、续传、commit、evict、restore |
| [MEMT_SGLANG_BOUNDARY.md](MEMT_SGLANG_BOUNDARY.md) | MemT 与 SGLang 的代码边界、补丁与稳定契约 |
| [research/](research/) | 上游 main 分支 U0–U3.5 的多租户设计与实现记录（见下方索引） |

推荐阅读顺序：

1. 先看 `RSI_THREE_PART_ARCHITECTURE_zh.md` 了解整体结构。
2. 再看 `MEMT_SESSION_STATE_FLOW_zh.md` 了解当前运行时怎么工作。
3. 最后看 `MULTIUSER_STATE_BACKEND_DESIGN_zh.md` 了解目标形态与差距。
4. 需要理解节点内多租户资源隔离、公平调度与执行授权时，阅读 `research/`。

## 上游多租户设计稿（main 分支 U0–U3.5）

`research/` 下的文档来自 `AURORAIST/memt:main`，是节点内多租户能力的设计与实现记录。
对应代码已合入 `src/memt_stack/`，直接复用，不另建一套实现。

与本地设计的分层关系：

- `MULTIUSER_STATE_BACKEND_DESIGN_zh.md`：跨会话、跨重启的长期状态后端（控制面、目录、快照、Agent）。
- `research/`：单节点内的物理容量预留、租户记账、公平调度与执行窗口授权。

### 规范层（V3.3.x / V3.4）

| 文档 | 主题 |
|---|---|
| [V3.4_UNIFIED_EXECUTION_PROTOCOL_CN.md](research/V3.4_UNIFIED_EXECUTION_PROTOCOL_CN.md) | 统一执行协议总规范 |
| [V3.3.2_SERVICE_LEDGER_CN.md](research/V3.3.2_SERVICE_LEDGER_CN.md) | 多维服务成本账本 |
| [V3.3.3_DEFICIT_FAIR_SCHEDULING_CN.md](research/V3.3.3_DEFICIT_FAIR_SCHEDULING_CN.md) | 等权 deficit 公平调度 |
| [V3.3.4_CROSS_MODULE_DISPATCH_PROTOCOL_CN.md](research/V3.3.4_CROSS_MODULE_DISPATCH_PROTOCOL_CN.md) | 跨模块执行授权协议 |
| [V3.3.5_VERSION_AWARE_LOCALITY_SCHEDULING_CN.md](research/V3.3.5_VERSION_AWARE_LOCALITY_SCHEDULING_CN.md) | 版本感知局部性调度 |
| [V3.3.6_COMMIT_PRESSURE_SCHEDULING_CN.md](research/V3.3.6_COMMIT_PRESSURE_SCHEDULING_CN.md) | 提交压力感知调度 |
| [V3.3.7_COMMIT_PUBLICATION_RECOVERY_CN.md](research/V3.3.7_COMMIT_PUBLICATION_RECOVERY_CN.md) | 提交、会话发布与故障恢复 |

### 实施层（U0–U3.5）

| 文档 | 主题 | 对应代码 |
|---|---|---|
| [U0_BASELINE_AUDIT_CN.md](research/U0_BASELINE_AUDIT_CN.md) | 基线锁定与能力盘点 | — |
| [U1_A_PAYLOAD_RESERVATION_RESULT_CN.md](research/U1_A_PAYLOAD_RESERVATION_RESULT_CN.md) | DiskStore payload 容量预留 | `matrix_memory/storage/storage.py` |
| [U1_BCD_IMPLEMENTATION_RESULT_CN.md](research/U1_BCD_IMPLEMENTATION_RESULT_CN.md) | 受管执行与完成承诺 | `matrix_memory/storage/`、`planning/completion.py` |
| [U1_COMPLETION_ENVELOPE_WORK_ORDER_CN.md](research/U1_COMPLETION_ENVELOPE_WORK_ORDER_CN.md) | 完成承诺任务书 | `matrix_memory/planning/completion.py` |
| [U1_EF_IMPLEMENTATION_VALIDATION_CN.md](research/U1_EF_IMPLEMENTATION_VALIDATION_CN.md) | 保护执行窗口（W/O）与验收 | `matrix_memory/planning/`、`execution/` |
| [U2_A_TENANT_ACCOUNTING_RESULT_CN.md](research/U2_A_TENANT_ACCOUNTING_RESULT_CN.md) | 租户借用账本修复 | `inference/runtime/tenancy.py` |
| [U2_BCD_IMPLEMENTATION_RESULT_CN.md](research/U2_BCD_IMPLEMENTATION_RESULT_CN.md) | 物理账本、服务积分与执行授权 | `inference/runtime/state_coordination.py`、`tenancy.py` |
| [U3_UNIFIED_BASELINE_WINDOW_BRIDGE_CN.md](research/U3_UNIFIED_BASELINE_WINDOW_BRIDGE_CN.md) | 统一基线迁移与执行窗口接入 | `runtime/matrix/matrix_memory_window_provider.py` |
| [U3_COORDINATED_SERVER_D0_CN.md](research/U3_COORDINATED_SERVER_D0_CN.md) | 串行多租户部署入口 | `runtime/server/factory.py`、`runtime/config.py` |
| [U3_4_SGLANG_TENANT_READY_SCHEDULING_CN.md](research/U3_4_SGLANG_TENANT_READY_SCHEDULING_CN.md) | SGLang ready queue 租户轮转 | `runtime/server/fairness.py`、`session/worker_sessions.py` |

常用入口（均在 `memt-stack/` 下执行）：

```bash
make dev-up          # 本地推理服务（默认 30362）
make dashboard       # 观测看板（默认 8099，代理 30362）
make state-service   # 多用户状态控制面（默认 8098）
make verify          # 端到端契约检查
```

对应代码：

| 能力 | 代码位置 |
|---|---|
| 推理运行时 | `src/memt_stack/inference/` |
| 观测看板 | `src/memt_stack/dashboard/` |
| 多用户控制面 | `src/memt_stack/state_service/` |
| 实验脚本 | `memt/inference/tools/experiments/` |
| 本地启动 | `scripts/dev-up.sh` |
