# GMMR 最终交付差距审查（2026-12-08）

> 历史审查快照，不代表最新统一研究分支状态。最新验收及未关闭门槛见 [R6.6 研究交付候选验收记录](design/R6.6_Delivery_Candidate_CN.md)。

> 审查类型：仓库静态审查 / 需求对照 / 分支与 CI 状态核对  
> 本次未运行单元测试、CUDA 测试、模型测试或性能实验。  
> 结论只区分“代码存在”“有测试覆盖”“有历史实测记录”“当前提交 CI 通过”，不互相替代。

## 1. 审查基准与仓库快照

本审查以项目主备份《General Matrix Memory Runtime 项目完整需求与设计备份 v1.0》和《GMMR MVP Architecture v1.0》为需求基准，并对照 GitHub 仓库中的规范、验收矩阵、README、VALIDATION、关键实现与分支状态。

| 项目 | 审查快照 |
|---|---|
| GMMR 产品主线 | `main`，HEAD `ce17298898c4a3c6b7117a585d4ef50c6011a163` |
| GMMR v2.0.1 基础能力 | `main` 的 Python Library / CPU / CUDA Runtime |
| GMMR Candidate/VABP 研究基线 | `research/r7-candidate-ownership`，HEAD `25e2a3e112e63bc32225c02717b42c7018c078b8` |
| GMMR R7.6 | `research/r7.6-memt-adoption`，HEAD `c12911dd49e1500a0cefe96a1ec7cd333e2ea6fa` |
| MemT R4 集成基线 | `integration/gmmr-r4-vabp`，HEAD `5769e8ce3354d1e941103afa919c523228dce9fa` |
| MemT R7.6 | `integration/gmmr-r7.6-candidate-adoption`，HEAD `a64146c3cf076c6e9cafa9d710167640de93ff7b` |

重要：GMMR R7 研究分支与 `main` 已分叉。GitHub compare 显示 R7 Candidate 分支相对 main ahead 219 / behind 1；R7.6 分支 ahead 223 / behind 1。不能将这些分支中的能力直接视为 v2.0.1 主线已交付。

## 2. 总体结论

GMMR 已经不是单纯原型。主线已经具备可安装的 Python Runtime、逻辑 Page/版本/事务、受限 DevicePool、Page Residency、Host↔HBM 迁移、顺序流式执行、双槽执行路径、持久化选项、Adapter SPI 和参考工作负载。

但“最初目标”仍未全部达到。当前最准确的定位是：

**已具备较完整的独立 Python 矩阵存储与受限 GPU 执行基础；通用语义规划、生产级算法 Adapter、C++ Core、完整 A/B/C GPU Conformance，以及 R7 Candidate/VABP 与 R7.6 MemT 路径的合流和真实 CUDA 验收，仍未形成一个统一、已验收的最终产品。**

## 3. 对照最初目标的交付矩阵

状态说明：
- **已实现/有测试**：代码和对应测试存在；不代表本次重新运行。
- **历史硬件验证**：仓库有明确的历史 GPU 结果；不代表当前 HEAD 重新跑过。
- **部分/受限**：只覆盖明确列出的子集。
- **分支待合流**：只存在于研究分支或集成分支。
- **缺失**：在当前仓库快照中未发现对应实现。

| 最初要求 | 当前证据 | 判断 |
|---|---|---|
| 独立 Runtime，不依赖 MemT/SGLang | `memt_stack.matrix_memory.Runtime.open`、CLI、Python package、standalone 文档与 smoke 入口 | **已实现**（Python 形态） |
| MemoryObject / Segment / Manifest / PageVersion / Snapshot | `gmmr/core`、`gmmr/storage`；验收矩阵 C-01…C-20 等 | **已实现/有测试** |
| Full / Partial / Sparse / Append / Resize | Transaction API 与 standalone tests；A/B/C quickstart | **已实现/CPU 参考路径有覆盖** |
| COW、CAS、Rollback、Snapshot 隔离、GC | Transaction、MetadataStore、Lifecycle；验收矩阵 C-16…C-36 | **已实现/有测试** |
| Host/HBM 副本、DevicePool、Lease、Event、Residency | `gmmr/device`；C-37…C-47 | **已实现**；CUDA 历史验证存在 |
| H2D/D2H、Pinned Staging、顺序流式执行 | `gmmr/execution`；C-41、C-48、C-49 | **已实现**；CUDA 历史验证存在 |
| 双槽 H2D/Compute/D2H Pipeline | `OverlappedStreamingExecutor`；C-50 | **已实现**；只对文档明确支持的 Page-local map/update 子集成立 |
| 受限 HBM 下的大矩阵执行 | 4 GiB 矩阵 / 1 GiB DevicePool 的历史记录；`standalone_cuda_4gib.py` | **历史硬件验证**；2.0.1 未重新测量该端到端记录 |
| A/B/C 共用同一 Core | `abcs_quickstart.py`：A 全量覆盖、B append、C sparse+region | **CPU 逻辑验收存在**；没有证据表明 A/B/C 全部在 GPU 有界执行路径上完成 Conformance |
| 通用 Memory Contract / Adapter SPI | `gmmr/adapters`；C-66、C-67；Reference Adapter 10/10 | **SPI 与参考适配器已实现**；真实生产 MemT Adapter 不在 GMMR 主包中 |
| 任意算法的语义图、合法分解与组合规划 | 主线有 Operation/依赖契约和有限执行路径；R7 研究分支新增 `gmmr/planning`、VABP Task/Tile Planner | **部分/分支待合流**；主线尚不是通用 DAG/语义计划编译器 |
| MemT Native GDN-2/WY 接入 | MemT 仓库 R4 VABP 与 R7.6 分支 | **集成代码存在于 MemT 分支**；R7.6 CPU 测试未运行，CUDA 验收待做 |
| Candidate Ownership / Adoption | GMMR R7 Candidate 分支新增 Candidate Registry、StageReceipt、Adoption 和 Pipeline 接入 | **分支待合流**；真实 CUDA 双槽所有权验收待做 |
| 独立 Python 安装与使用 | `pyproject.toml`、wheel、CLI、standalone docs、clean-venv smoke 记录 | **已实现/历史验证** |
| C++ Core / C++ Bindings | 主线包清单为 Python `gmmr/`，依赖 NumPy，CUDA 通过可选 PyTorch；仓库树未发现 C++ `include/`、`src/`、CMake 工程 | **缺失**（若仍属于 V1 必交付范围） |
| 独立 Service/RPC | Master Backup 定义为未来可扩展，不是 V1 必需 | **明确后置，不计当前缺口** |
| 多用户公平调度 | Master Backup 明确排除 | **非目标，不计当前缺口** |
| 异步 Reduce | v2.0 契约明确选择顺序 Reduce（C-56 ➖） | **已明确不做，不计当前缺口** |

## 4. 最重要的差距与风险

### P0 — 当前 main 的 GitHub CI 不是绿色

GMMR `main` 当前 HEAD `ce172988...` 对应 GitHub Actions run #64（2026-12-08）结果为 **failure**：
- Docs job：success
- Build job：success
- Smoke job：success
- 8 个 OS/Python 测试矩阵 job：failure
- Lint job：failure（Pyflakes 步骤失败）

因此，仓库 `VALIDATION.md` 中 v2.0.1 的本地 335 tests 记录不能替代当前 HEAD 的 CI 状态。验收矩阵 C-70 仍写“远端 CI 首跑待推送”，与已经发生的失败运行不一致，应在修复后更新为真实结果。

本次没有下载/解析失败 job 日志，也没有重跑测试，故**不能声称已定位 CI 失败根因**。

### P0 — 新增 grouped-matrix 失败清理存在静态缺陷

在当前 main 的 `gmmr/core/managed.py`：
- `shells` 保存的是五元组：`(handle, object_id, segment_id, descriptor, array)`；
- pack 写入或元数据构建失败时，将整个 `shells` 传给 `_rollback_candidates(..., shells, ...)`；
- `_rollback_candidates` 最后直接执行 `_discard_shell(runtime, handle)`；
- 但 `_discard_shell` 需要的是具有 `object_id` 的 MatrixHandle，而不是五元组。

因此，在该 grouped-create 失败回滚路径中，清理代码会把 tuple 当成 handle 使用，可能触发二次异常并掩盖原始失败。应改为从每个 shell tuple 中提取 handle，并为“创建 shell 中途失败 / pack 写入失败 / journal 前失败”分别保持清理幂等。

这是静态代码审查发现，**未通过故障注入实测**；需要优先修复并新增回归用例。

### P1 — 主线的通用语义规划仍弱于最初架构

Master Backup 的核心研究问题不仅是“把矩阵分页”，而是让 Adapter 描述计算语义和合法分解，再由 Runtime 规划工作集与执行。

当前 main 的通用 API 能管理多种矩阵形状和更新方式，但实际自动执行能力有明确边界：
- 双槽主要覆盖对齐完整 Page 的 unary / 有限多输入 map/update；
- Region 路径只覆盖内置 affine/add；
- Reduce 采用顺序路径；
- gather、稀疏流式写、append 流接口存在，但没有全部接入自动分块执行器；
- 任意算法 DAG、跨 Tile 全局依赖和任意递推调度没有在 main 中形成完整通用执行闭环。

R7 分支的 VABP Planner（Task Ready Window、Resource Observation、Task/Tile 选择等）是向原始研究目标靠近的重要工作，但仍属于独立研究分支，不能当作 main 的现有稳定能力。

### P1 — 生产 MemT Adapter 与参考 Adapter 必须区分

GMMR main 的验收矩阵 C-67 记录的是 MemT 参考适配器和 MemT-shaped example；Roadmap 也明确真实 MemT 适配器独立发行（`gmmr_memt`），GMMR 仓库只保留最小参考示例。

因此：
- “Adapter SPI 已实现”可以成立；
- “GMMR 主包已经内置生产级 MemT Adapter”不成立；
- 真实 MemT Native 接入代码位于 MemT 仓库的 R4/R7 集成分支。

README 能力表中“MemT and other matrix-memory adapters: Not yet implemented”与验收矩阵 C-67“reference adapter 已实现”表达不一致，应统一为“Reference Adapter 已实现；生产 MemT Adapter 独立集成/发行”。

### P1 — R7.6 尚未成为两个仓库的统一可交付版本

当前分支与 PR 关系：
- GMMR R7.6 分支基于 `research/r7-candidate-ownership`；PR #4 是 Draft，且是文档变更，不是将 R7 实现合并到 main。
- MemT R7.6 分支基于 `integration/gmmr-r4-vabp`；PR #1 是 Draft，包含 Runtime 接线、CPU 集成测试和 CUDA checkpoint arm。
- MemT R7.6 的验收文档明确写明 CPU 测试“已添加但未运行”、CUDA 数值等价、H2D 节省和真实失败回滚均 Pending。
- GMMR R7.5 文档也明确真实 CUDA Event/Pinned/双槽故障矩阵待验收。
- GMMR R7 研究分支没有对应的 GitHub Actions workflow run；MemT R7.6 分支也没有 workflow run。

此外，MemT 的 `inference/MATRIX_MEMORY_R7_6_CANDIDATE_ADOPTION.md` 仍写“retention 只要求 native + pipeline”，而当前 Executor 已进一步要求 `matrix_memory_vabp=True`。代码与该说明需要同步。

### P1 — C++ 交付范围未关闭

Master Backup 的 V1 独立 Library 交付描述包含 Python Package、C++ Core、CUDA Backend 和 Python/C++ Bindings。当前主线是 Python 包，CUDA Backend 由 Python/PyTorch 路径调用；未发现 C++ Core 或绑定工程。

如果 C++ Core 仍是原始 V1 必需项，它是明确缺口；如果项目已决定先以 Python Library 为 V1，则应由用户正式冻结该范围变更，不能默默把它算作完成。

### P2 — Host-resident 设计与当前后备存储实现需统一口径

Master Backup 将 V1 主体状态描述为 Host-resident，并将 Durable Recovery 后置；当前 GMMR 实际使用 DiskStore backing、bounded Host PageCache 和可选 durable storage。

这可能是合理的工程演进，但两者的保证不同：
- pageable Host / Host PageCache 是进程内缓存；
- DiskStore 是本地后备存储；
- durable 模式才有明确的崩溃恢复保证。

需要明确最终产品的“主体状态”究竟是 Host-resident 还是 Disk-backed，并把资源预算、性能目标和文档统一到同一语义。

## 5. 当前主线已具备的可靠基础

以下能力在 GMMR main 的 v2.0 验收矩阵中有明确实现位置和测试映射：
- rank-N Descriptor、PageMap、Region；
- PageVersion / SegmentVersion / Manifest / Snapshot；
- Full overwrite、append、resize、dense region、sparse writes；
- CAS 冲突、Rollback、旧 Snapshot 隔离；
- DiskStore、Host PageCache、校验和、容量准入；
- PageLease、Snapshot-aware GC；
- DevicePool、DeviceLease、Event、Pinned staging；
- Page Residency、H2D/D2H、LRU；
- Sequential streaming、双槽 map/update；
- Python standalone API、CLI、wheel、API freeze；
- Adapter SPI 与 Reference Conformance。

仓库 VALIDATION.md 记录了 v2.0.1 的本地 335 tests、coverage 87%、wheel/clean-venv smoke，以及此前版本的 RTX 4060 CUDA 4 GiB / 1 GiB 结果。必须注意：其中 4 GiB / 1 GiB 端到端测量明确标注为 v2.0.0 历史结果，并未在 v2.0.1 重跑。

## 6. 最终交付建议顺序

现在不建议继续增加 R7.x 新模块。建议按以下顺序收敛：

1. **主线恢复绿色**：获取并修复当前 main CI 的 Pyflakes 和测试失败；修复 grouped-create rollback tuple/handle 缺陷；补失败路径回归。
2. **冻结产品边界**：确认 V1 是否只交付 Python Library，还是必须包含 C++ Core；确认 Host-resident 与 Disk-backed 的目标语义。
3. **统一验收矩阵**：把 README、ROADMAP、Acceptance Matrix、VALIDATION 的 Adapter/CI/版本状态统一；不要把参考适配器写成生产 MemT Adapter。
4. **合流 R7 核心能力**：评审 R7 分支相对 main 的 219+ commits，先处理 main 落后提交和大分支差异，再决定分批 PR；不能直接把整个研究分支当作一个小补丁合并。
5. **关闭 MemT R7.6**：先完成代码与文档一致性，再运行 CPU 回归、真实 CUDA Event/Pinned/双槽故障矩阵、真实模型数值等价和后继 Query H2D 对照。
6. **补齐通用性证据**：A/B/C 不只做逻辑事务测试，还要明确哪些工作负载支持 GPU streaming、哪些必须 materialize、哪些 infeasible；增加第二个非 MemT Adapter 证明算法无关性。
7. **最终发布**：干净环境安装、API 示例、跨平台 CI、GPU 验收、资源上界和性能对照全部有可复现记录后，再发布统一版本。

## 7. 本次审查结论

**GMMR v2.0.1 主线：已具备可独立使用的 Python Runtime 基础，但当前最新 main CI 失败，不能标记为当前绿色稳定交付。**

**GMMR R7/VABP：包含重要的研究实现，但仍是与 main 分离的研究分支，且真实 CUDA 验收未完成。**

**MemT R7.6：代码已推送到集成分支，CPU 测试未运行，真实 CUDA 验收待完成。**

**最初项目目标：尚未全部完成。** 最大差距不是缺少更多模块，而是通用语义规划没有合入稳定产品、生产 Adapter/第二种算法 Conformance 不足、C++ 范围未决、GPU 通用性和 R7.6 所有权链路尚未完成真实验收，以及当前 main CI 未通过。

本审查没有运行任何测试或实验。所有“已测试/已验证”表述均指仓库已有的测试映射或历史验证记录，不代表本次重新执行。
