# GMMR 独立矩阵状态运行时设计

GMMR 提供可版本化的多维矩阵，以及在固定资源预算内执行读、改、算的能力。应用提交矩阵和操作，运行时负责分块、驻留、传输、调度和发布。默认路径由内置矩阵操作定义，足以独立使用和验收。

本文描述目标架构。v1.0.0 已验证的顺序和双槽执行是实施基线，v1.1.0 的可用范围见 [独立运行时使用说明](standalone.md)。术语见 [术语表](glossary.md)。

## 1. 默认使用路径

运行时创建时选择设备和预算。导入矩阵时，系统根据形状、数据类型和存储配置选择初始布局。执行操作时，系统按具体访问范围和可用字节选择计算 Tile 与流水线深度。应用通过句柄传递矩阵，通过 Snapshot 固定读取版本。

示例使用当前进程内原子发布。

```python
import numpy as np

from memt_stack.matrix_memory import AffineOperation, Region, ResourceBudget, Runtime, SumReducer

data = np.arange(16, dtype=np.float32).reshape(4, 4)
inspect_region = Region((0, 0), (2, 2))

budget = ResourceBudget(
    device_bytes=1 << 30,
    host_payload_bytes=256 << 20,
    pinned_bytes=32 << 20,
    storage_bytes=16 << 30,
    cached_metadata_entries=65_536,
)

with Runtime.open(device="cuda:0", budget=budget) as runtime:
    state = runtime.create_matrix(data)
    with state.snapshot() as before:
        update = runtime.map(AffineOperation(2.0, 1.0), state, destination=state)
        total = runtime.reduce(state, SumReducer()).value
        old_region = state.read(region=inspect_region, snapshot=before)

    print(update.report)
    print(total)
```

- `Runtime.open()` 提供设备和预算默认值。显式指定 CUDA 时，设备不可用应在打开时失败。显式 Budget 优先，默认预算可通过运行时配置固定并在报告中打印。
- `map(op, *sources, destination=None)` 返回结果句柄和执行报告。传入 `destination` 执行一次 COW 更新。已有 `MemoryHandle.begin_transaction()` 提供覆盖、追加和区域写入，保留显式 `commit()`。
- 大矩阵使用按 Region 导入和迭代读取。导入一组区间时验证覆盖和边界，再发布初始版本。整矩阵 `read()` 是显式物化操作，预算不足时在分配前返回错误。
- 算法可作为操作插件接入。常见任务用内置操作完成，低层 DevicePool、Lease、Stream 和输入输出绑定仍可用于内核开发和调试。

## 2. 分层与职责

```mermaid
flowchart TD
    API["应用接口 · Matrix · Operation · Budget"] --> PLAN["Planner · Snapshot · AccessPlan"]
    PLAN --> EXEC["执行器 · 有界任务调度和依赖"]
    EXEC --> PAGE["PageStore · 缓存 · 副本 · Lease"]
    EXEC --> POOL["DevicePool · Pinned Staging · CUDA Event"]
    EXEC --> TX["Transaction · 输出覆盖校验"]
    TX --> CANDIDATE["DiskStore · 候选 Page 的成组存储"]
    TX --> ROOT["ObjectStore · 原子发布 Manifest"]
    PAGE --> CANDIDATE
```

| 概念 | 决定什么 | 何时可以改变 |
|---|---|---|
| 逻辑 Page | 版本映射、局部更新、COW 和校验的粒度 | 创建或显式重布局时，同一个已发布版本的布局固定 |
| 计算 Tile | 单次内核处理的逻辑区间及依赖 | 规划时在操作允许的分解内选择 |
| 传输批次 | 一次准备或提交哪些物理区间 | 执行时按就绪状态、连续性和剩余预算合并 |
| 磁盘区段 | 一组物理连续的 Page 数据及其索引 | 存储布局和回收时调整，PageVersion 的标识保持稳定 |

这四种粒度独立。例如保留 64 × 64 的逻辑 Page 来支持细粒度更新，仿射变换可以把四个相邻 Page 编成一个计算 Tile。磁盘连续区域可以按批读取。如果一次设备拷贝要求源和目标连续，两端均连续时才能合并成一次 DMA，否则按同一批提交多个子拷贝。

## 3. Planner 与执行器

1. 在一个 Runtime 元数据临界区内捕获所有输入 Manifest 与目标基准 Manifest。相同对象复用 Snapshot。同一操作中的所有 Tile 固定读取这些输入版本。
2. 根据 Operation 解析输入 Region、输出覆盖和需保留区域。内置仿射、加法和逐区间写入提供各自的分块规则。自定义操作须给出可用的分块、依赖、计算 dtype、Workspace 上界和合并规则。
3. 将 Region 绑定到 PageVersion 与区间。独立 Tile 使用惰性迭代，归约只保留有界部分结果。规划器选择满足预算的 Tile，再选择顺序或双槽，并在创建新输出之前检查最小工作集。
4. 执行器只调度依赖满足的任务。每个任务先预留输入副本、输出空间、Workspace 和全部必要的传输缓冲，再提交 H2D 和内核。预留失败时撤销本轮预留，优先完成已在途的输出。已有可用槽位时，单拷贝引擎先提交下一批就绪的 H2D，再提交依赖当前计算的 D2H。
5. 输出按覆盖关系交给事务。同一候选 Page 只有一个组装所有者，多个任务可以交付经验证的互不重叠区间。覆盖不足或写入重叠时，事务在发布前失败。

分块须保持算子语义。整数和保持精确，浮点归约的默认逻辑分片和合并顺序由操作固定，调整物理 Tile、Stream、传输批次或槽位数时沿用同一数值规则。需要跨 Tile 数据的操作须显式声明依赖。存在全局依赖且无法形成合法有限工作集时，Planner 在执行前报出原因。

同一个计划可以跑顺序执行，用于正确性对照。设备预算只够容纳一个合法 Tile 时，自动使用顺序模式。同步后的资源可以逐批回收，后续调度深度可以缩小。已经绑定的输入版本和算子数值规则保持固定。

**预算合同**

| 预算项 | 所计资源与满额时的行为 |
|---|---|
| DevicePool | 同时驻留或被事件保护的输入、输出和 Workspace，计入对齐空隙。回收空闲副本后仍不足时停发后续任务 |
| Host payload | 普通缓存、页片段、候选组装和传输临时数据。固定窗口并施加反压 |
| Pinned Host | 在 Host payload 总预算中的独立子上限。事件确认前保留槽位，禁止借给其他任务 |
| 存储 | 活跃版本、候选数据和待回收数据。按本次可能变更的 Page 预留候选数据配额，写入失败时中止事务 |
| 元数据 | 限制缓存条目数与未完成任务数。长期 Page 索引可分页读取，使用分页索引前按已有索引上限准入 |

预算覆盖运行时管理的分配。CUDA 上下文、用户数组等外部分配在报告中独立说明。第一版按单 GPU 运行，每个 Runtime 同时只准入一个计算任务，任务内允许双槽并行。调用方可以持有旧 Snapshot 读取和提交独立的 Host 事务。

若已有逻辑 Page 大于设备预算，能够局部分解的操作从后备读出合法区间，使用临时 DeviceLease 承载 Tile。整页驻留表仍以完整、已校验的 PageVersion 为准。部分写入按有界顺序从旧页读取需保留的区间并补齐候选 Page，可用流式组装避免额外预留整页 Host 内存。

## 4. 写入一次，按引用发布

实测 16 MiB 仿射任务用 1,024 个逻辑 Page，在 RTX 4060 上一次共耗时 9.17 秒。逐页暂存用 2.35 秒，提交用 3.36 秒，两项合计约 62%。现行 `StagingStore` 为每页生成暂存文件，`Transaction.commit()` 重读这些文件并写成正式副本。GPU 的 Stream 不覆盖这段提交工作。  
[验收记录](https://github.com/gmmr-project/gmmr/blob/main/VALIDATION.md) · [现行暂存](https://github.com/gmmr-project/gmmr/blob/main/gmmr/storage/staging.py) · [现行提交](https://github.com/gmmr-project/gmmr/blob/main/gmmr/core/transaction.py)

目标路径将候选 Page 一开始就写入可被发布 PageVersion 引用的连续磁盘区段。多个候选页可以共用同一个文件，每页的内容仍由独立的偏移、长度、几何信息和校验值识别。

1. **收集候选区间**。全量覆盖的页直接接收新值。局部写入保留旧版本中未变更的区间。同一批次中的重复稀疏坐标由校验拒绝，多次写调用依次应用，跨页更新拆成各自的候选页。
2. **形成完整候选 Page**。按固定顺序写数据并计算校验值，验证覆盖、长度和几何信息。用一个有界 Host 写入窗口将多页写入连续区段。将候选区段封存前，写入者独占其所有权。
3. **发布**。写入完整后，准备 PageVersion、PageMap 和新 Manifest。创建新矩阵时一次插入已就绪的对象根。更新现有矩阵时，检查目标仍指向基准 Manifest 并原子换根。提交直接引用已封存的区段。
4. **回收**。发布后转移候选区段的所有权。旧内容在旧 Snapshot、其他版本或活跃 Lease 仍引用时继续保留。同一区段混有活跃页和死页时，可以在独立预算下合并活跃数据，验证并切换副本映射，再按 Lease 安全回收旧区段。

**故障与并发**

| 发生时点 | 对调用方可见的结果 |
|---|---|
| 分配、计算、DMA 或候选写入失败 | 旧 Manifest 可读，候选内容对外不可见，故障返回后由清理路径回收已安全释放的资源 |
| 竞争写入已经切换目标根 | 本次提交返回版本冲突。调度器不自动重跑已经执行的更新 |
| 根已经切换，清理失败 | 返回已发布版本，清理问题附在 `cleanup_errors` 中 |
| CUDA Event 无法证明完成 | 相关 Lease 和 pinned 槽位隔离，确认安全后再回收 |

默认一致性为单矩阵原子发布和稳定输入 Snapshot。相关输入在一个元数据时刻读取，跨对象的多笔写事务仍各自发布。若应用需要多矩阵作为一组对外可见，需在未来扩展中增加统一的发布根。

进程内发布和崩溃恢复是两个单独的合同。将来提供显式持久模式时，先同步候选内容及其目录，再提交持久化元数据根并确认给调用方。重启时只恢复已提交的根，未引用候选区段按恢复策略清理。持久模式须通过目标文件系统上的崩溃注入测试后开放。

## 5. 独立验收工作负载

| 场景 | 必须检查 |
|---|---|
| A 固定形状覆盖与仿射 | 结果逐元素正确，新版本一次发布，旧 Snapshot 每页可读 |
| B 沿轴追加 | 跨越已有边界 Page 时，旧区间保留，新增区间和新形状同时可见 |
| C 局部与稀疏更新 | 覆盖跨 Page 区域、重复坐标、只写一个小区域的情况，验证未变更 PageVersion 被复用 |
| 多输入与全矩阵归约 | 固定同一元数据时刻的输入，混合 dtype 按既定规则计算，整数归约精确，浮点按声明的顺序和误差标准比较 |
| 单 Page 大于池 | 可分块的内置操作成功完整执行，依赖全量的操作在计划阶段失败 |
| 4 GiB 输入与 1 GiB DevicePool | 顺序与可用流水线执行同一事务，输出逐页校验，报告预算和峰值。可注入中途故障、写入失败及发布冲突 |
| 16 MiB 仿射原始配置 | 固定逻辑 Page、同一 DevicePool 和同一结果语义。至少五组交错测量，报告中位数、尾延迟、各阶段时间、文件操作次数和候选数据写入量 |

存储路径的验收分两步。先用计数器证明每份候选 Page 的 payload 只写一次，提交阶段不重读整份输出。再在相同资源预算与输入下测量端到端耗时。硬件物理重叠使用设备时间线验证，单列长核诊断和实际负载。

## 6. 实施顺序

1. **建立默认入口。** 在现有 `Runtime` 上提供自动建池、矩阵导入、内置操作和报告。复用已验证的 CPU 与顺序基线，先让调用方只通过默认 API 完成 A/B/C。
2. **替换事务输出路径。** 扩展 `DiskStore` 的区段索引，将 `StagingStore` 的候选内容直接变成可发布的副本引用。集中验证发布、回滚、竞争和候选回收，先测量省下的 I/O。
3. **分离 Page 和计算 Tile。** 扩展 `AccessPlan` 的 Region 绑定、覆盖检查和字节准入。支持一个 Page 的部分读取、多 Page 的合并处理与有界传输，顺序和双槽使用相同计划。
4. **完成整系统验收。** 用 A/B/C、归约、并发故障、4 GiB 超预算和原始 16 MiB 基准对照。算子插件和特定记忆算法按需接入，验收直接使用内置操作。
