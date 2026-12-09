# U0 — 实现基线锁定、能力盘点与 SQLite 决策
日期：2026-12-09
状态：仓库/源码/远程 CI 核对完成；当前统一环境安装、回归和 GPU 基线尚未执行。U0 未通过完整验收。
上位规范：[V3.4](V3.4_UNIFIED_EXECUTION_PROTOCOL_CN.md)

## 1. 锁定来源

| Repo/ref | Commit | 用途 |
|---|---|---|
| AURORAIST/gmmr:gmmr-core | fa4101d8c294612961d3e0fab36cdd8f18b3cfa7 | 独立运行时 |
| AURORAIST/gmmr:gmmr-memt | ad1973c7d55ea2c24745fb5b0c0c3df8b755f3fb | native head/GMMR adapter |
| AURORAIST/gmmr:memt-main | 7f19efa9dfc84785e84b786258f360f486de0a48 | 原生多租户服务来源 |
| AURORAIST/gmmr:memt-serving | 37b96028e2e048becf9e03bb56a292b9b0c72090 | 生命周期来源 |
| AURORAIST/gmmr:main | ce17298898c4a3c6b7117a585d4ef50c6011a163 | 历史稳定版本，非集成目标 |
| AURORAIST/memt:main | 87ad96336da0e4a2f104159b8560ed66a54bf31a | V3.4 设计基线及 native 服务代码 |

实施分支：AURORAIST/memt:integration/v3.4-unified，基于包含本文的 main 提交建立；以实际创建结果为准。GMMR 保持独立安装依赖，实施修改时另行锁定 SHA。本文不修改推理代码、不合并历史分支、不删除已有分支。

固定现有 inference/pyproject.toml 声明：Python>=3.11，torch==2.11.0，sglang==0.5.16，transformers==5.12.1，flashinfer-python[cu13]==0.6.14，sglang-kernel==0.4.5。GMMR Python>=3.10，numpy>=1.24，可选 torch CUDA。实际部署需先确认驱动、CUDA、ABI、GPU 架构及 checkpoint 匹配，不自动升级。
SGLang patch base=fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1；state-provider patch SHA256=8d7332bca878fc33363d0a04ad925e0cb044e7027b74f91a255d3025ea1228d1。所有 patch 及基线文件哈希按 inference/patches/manifest.json 实际校验。

## 2. 真实能力盘点（存在实现 != 当前验证通过）

| 模块 | 已有实现、复用位置 | 尚需补齐/独立验收 |
|---|---|---|
| M1 Page/Version | gmmr/core、device/residency.py、core/lifecycle.py | 真实 E/W/O、版本与 allocator 身份契约 |
| M1 更新执行 | planning/update_admission.py、update_scheduler.py、vabp.py、execution/page_output_pipeline.py | 全事务完成承诺、真实 reserve、保护 W、bounded grant、只读 preview |
| M1 事务 | core/transaction.py、group.py、storage/durability.py | D0 完整 session 发布、D1 durable holds 与恢复（U5） |
| M1 GPU | device/candidate.py、page output pipeline、CUDA examples | 当前统一版本真实 CUDA、COT 与 W 的兼容验收 |
| Adapter | gmmr-memt 的 gmmr_backend.py、gmmr_native_step.py、tests/matrix/test_gmmr_adapter.py、test_gmmr_backend.py、test_gmmr_vabp.py | native safe point、owner 隔离、合法工作上界、数值与多轮对照 |
| M2 准入 | MemT runtime/tenancy.py、server/fairness.py | physical/holder/role 分账、乱序 release、actual-work deficit、原子授权 |
| M2 成本 | runtime/matrix/ledger.py | active integrals、异步去重、预扣/结算、batch 守恒 |
| M3 D0 | runtime/session/worker_sessions.py | 完整 StateSet、幂等、reader pin、统一发布 |
| M3 生命周期 | memt-serving runtime/snapshots.py、continuation.py、placement.py、policy.py | 选择性迁移；精确兼容与恢复契约；D1 待 U5 |
| M2 优化 | 已有 M1 VABP/VE-VABP 与粗粒度公平 | 外层 locality、CP-Ready 尚是设计，不冒充实现 |

固定源码目录：
- https://github.com/AURORAIST/gmmr/tree/fa4101d8c294612961d3e0fab36cdd8f18b3cfa7
- https://github.com/AURORAIST/gmmr/tree/ad1973c7d55ea2c24745fb5b0c0c3df8b755f3fb/inference
- https://github.com/AURORAIST/gmmr/tree/37b96028e2e048becf9e03bb56a292b9b0c72090/inference
- https://github.com/AURORAIST/memt/tree/87ad96336da0e4a2f104159b8560ed66a54bf31a/inference

## 3. 证据审查

- GMMR core 的锁定 SHA 有两次已完成 success 的 Actions run：48216769506、48072185380。核对前者 jobs：12/12 success，8 个 Windows/Linux Python3.10–3.13 测试组合及 lint、docs、build、smoke。CI 安装 dev extras，没有 GPU runner 或显式 CUDA 安装；不作为真实 GPU 证据。
  https://github.com/AURORAIST/gmmr/actions/runs/48216769506
- MemT main 锁定 SHA 查询 Actions runs 返回 0；该 tree 未见 .github/workflows。不能据此断言此前无测试，而是当前 SHA 无可用 Actions 验收证据。
- GMMR README 有既有 CUDA 验证记录；gmmr-memt 的 inference/GMMR_R4_VABP_MEMT_VALIDATION.md 明确该阶段真实 CUDA 尚待执行。当前统一版本不得继承旧测量为新通过。
- Git tree 仅用于确认测试文件存在；不把文件数当作测试用例数。
- MemT README 的既有质量记录明确潜在记忆召回 0/8、完整历史 replay 8/8。该 checkpoint 可以用于系统路径验证，不足以支撑有效长期记忆质量主张。真实模型基线必须区分路径正确、数值等价、记忆质量。
- Nano/Flash/Pro 部署脚本分别声明多 GPU 配置，不能直接认为适用于 V3.4 单 GPU。优先核对 README 中已有小模型（例如 MemT-Qwen3.5-0.8B-Initial）的真实权重和硬件适配；当前未确认用户服务器具备权重或显存。

## 4. SQLite：明确不作为 U0–U4 的强制依赖

在锁定代码上查询 GitHub code search：gmmr sqlite 返回 0；memt 返回 V3.3.7 文档一项。直接读取 V3.4 也明确提及 SQLite，说明搜索索引并不完整。核对四个相关 tree 没有 sqlite 命名或 .db 文件；读取 WorkerSessions、Ledger、TenantPool 无 SQLite 字样；这不是所有历史代码/第三方依赖的穷尽扫描。
已知设计中的使用：
- [V3.3.7 §4.1](V3.3.7_COMMIT_PUBLICATION_RECOVERY_CN.md)：D1 持久元数据 catalog 的候选实现；SessionRecord、TurnIntent、RootRefs、TurnReceipts、RetireQueue。
- [V3.4 §8](V3.4_UNIFIED_EXECUTION_PROTOCOL_CN.md)：保守的参考实现，明确可复用 GMMR Journal，不是已实现 API。
- M1 的 PageVersion/Manifest/pack/Journal 不迁入 SQLite；GPU、DMA、页表、配额、成本、调度均不依赖 SQLite。

ADR-U0-01（明确收敛此前候选选型）：U0–U4 D0 首版不引入 SQLite，复用 WorkerSessions/内存 SessionRecord。U5 首先审查 GMMR Journal 是否可扩展为唯一持久会话提交目录，能否满足 provider-neutral root/hold、幂等回执、崩溃恢复、真实容量与有界 GC。若合适则复用；若需要独立跨后端元数据事务才评估 SQLite。SQLite 只存引用、版本、回执等有界元数据，不存完整矩阵。SQLite 本地 ACID 不能自动覆盖外部文件/GPU 状态，仍须先 durable prepare 与 hold 后唯一 session decision。不得并行维护两套可决定同一会话提交的权威。U5 未验证，不预先引入数据库 server、SQLite schema 或 fsync 热路径。

## 5. U0 实际验收执行单（尚未运行）

在独立工作目录及环境执行，避免覆盖当前运行中的服务。先记录 git rev-parse HEAD、git status --short、Python、pip freeze、nvidia-smi、torch.cuda.is_available 与 GPU/driver；不要泄露认证密钥。依赖安装前检查已有环境与 GPU，使用已有正确 CUDA PyTorch。若任一步失败，记录完整失败原因，不继续宣称通过。

GMMR（README 与 CI 已核对的命令）：
```bash
git clone -b gmmr-core https://github.com/AURORAIST/gmmr.git gmmr-u0
cd gmmr-u0
git checkout --detach fa4101d8c294612961d3e0fab36cdd8f18b3cfa7
python -m pip install -e '.[dev]'
python -m pytest -q tests
python -m gmmr --device cpu
# 仅在 CUDA-enabled PyTorch 和实际 GPU 就绪后运行：
python -m tests.device.examples.device_lease_cuda
python -m tests.device.examples.page_residency_cuda
python -m tests.execution.examples.overlapped_streaming_cuda
python -m tests.execution.examples.standalone_cuda_4gib
```

MemT（首轮用现有已正确部署的 server 环境，核对依赖后再安装；pytest 为当前 pyproject 的测试发现配置）：
```bash
git clone -b integration/v3.4-unified https://github.com/AURORAIST/memt.git memt-u0
cd memt-u0/inference
git rev-parse HEAD
python -m pip install -e .
python -m pytest -q tests
```
server extras 按 README 与已锁定环境安装/验证；不要在未知环境盲目替换 torch/sglang。记录 skipped 和其原因。核心原生服务使用匹配的 patch manifest 与已验证 checkpoint，先 dry-run，再真实单用户、多轮与双用户对照。启动参数从 README/实际 launcher 取，不凭空假定用户模型路径。U0 不宣称已有 GMMR 服务集成测试通过，现有 adapter 对照见原分支 R4 文档。

## 6. Gate 与下一步

| 项目 | 当前结果 |
|---|---|
| 源码 SHA / patch / 版本声明锁定 | 已核对 |
| 实现能力和缺口盘点 | 已完成 |
| core 远程 CI | 已核对 success |
| MemT 当前 SHA CI | 无运行记录 |
| 统一环境安装与完整 CPU 回归 | 待执行 |
| 真实 GPU/模型基线 | 待执行 |
| SQLite 不阻塞 D0 的 ADR | 已明确 |
| U0 总验收 | 尚未通过 |

U0 通过后并行 U1 M1 E/W/O 真实预留、U2 M2 资源与服务账本；U3 才统一真实模型路径。不要重写已经存在的模块。开发 Agent 必须提供实测命令、日志、SHA、测试数、skip、失败与 GPU 证据，不能将本文当作新测试通过记录。
