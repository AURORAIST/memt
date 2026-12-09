# GMMR Specification v2.0（契约层）

**状态：** Frozen。2.0.0 发布后 Stable 面只增不改不删。
**适用实现：** `gmmr` 2.0.x
**规范用语：** **必须**（MUST）、**应当**（SHOULD）、**可以**（MAY）、**不得**（MUST NOT），按 RFC 2119 解释。
**文档层级：** 本文件是 L1 契约层，只定义跨里程碑稳定的合同。具体算法、数据结构选型和分步实施写在 `docs/ROADMAP.md` 对应的里程碑设计里。

**与历史版本的关系：**

- v1.0 与 v1.2 的设计稿与规范正文不再随仓库发布，只保留在 git 历史中；仓库只携带当前生效契约。
- v1.3–v1.5 没有单独发布规范正文，其决议已合并进本文件 §6.5、§8.4、§8.6、§8.7、§13、§14。
- Stable / Experimental 名单以 [`api_surface_v2.0.txt`](../../api_surface_v2.0.txt) 为唯一真值，由 `tests/test_api_freeze.py` 强制。

**状态标记：** 2.0 起不再使用 `[待修]` / `[目标]` 标记。本文件只描述已实现且被回归测试覆盖的行为；未实现的能力写在 §12.2 与验收矩阵的 `➖` / `⏳` 行。

---

## 1. 范围

### 1.1 本规范定义什么

1. 逻辑身份与版本体系，以及哪些对象不可变。
2. 必须始终成立的不变量，以及每条不变量的强制点。
3. 公开 API 的稳定性分级、签名语义、所有权与生命周期规则。
4. 资源预算的计量口径与超限行为。
5. 执行模型的能力矩阵与选择规则。
6. 并发、GC、Lease、Event 的保证与不保证。
7. 存储分层、校验与持久化边界。
8. 验收判据与"完成"的定义。

### 1.2 本规范不定义什么

- 单个里程碑的内部设计（如持久化文件格式、Transfer Batch 合并策略、Adapter SPI 的具体接口形状）。
- 具体记忆算法（MemT 等）的数学语义。
- 跨进程、多租户、多 GPU 调度。
- 性能目标数值（由基准测试记录，不作为契约）。

### 1.3 非目标（v2.0 明确不承诺）

- 跨进程共享一个 Runtime，或跨进程发布可见性。
- 任意自定义算子的自动分块；未声明分块合法性的算子必须显式失败。
- 对用户自行分配的 GPU/Host 内存记账。
- 异步/乱序归约（见 §6.6）。
- 任意 DAG 依赖调度、自动依赖推断、跨矩阵依赖（见 §6.5 的依赖闭包边界）。

---

## 2. 术语与身份

### 2.1 对象层级

```text
Runtime
└── MemoryObject（对外表现为 MemoryHandle）
    └── Segment（稳定逻辑身份 segment_id）
        └── SegmentVersion（不可变；含 PageMap 与 MatrixDescriptor）
            └── PageVersion（不可变；逻辑 Page 的一份内容）
                └── Replica（物理副本：SSD / HOST / DEVICE）
```

- **Manifest** 是一个可原子发布的版本根，指向一个 `SegmentVersion`，并带单调递增的 `generation`。
- **Snapshot** 是对某个已发布 Manifest 的稳定引用，是 GC 根。
- **Transaction** 针对一个基线 Snapshot 做 COW 更新，提交时切换对象根。

### 2.2 四种"版本/代"必须区分

| 名称 | 归属 | 语义 | 何时变化 |
|---|---|---|---|
| `content_generation` | PageVersion | 内容版本号 | 每次生成新 PageVersion |
| `layout_epoch` | LayoutDescriptor / SegmentVersion | 布局纪元 | 显式重布局时 |
| `allocation generation` | DevicePool `_Allocation` | 物理分配代号 | 同一偏移被重新分配时 |
| Manifest `generation` | Manifest | 对象版本号 | 每次成功提交 +1 |

ID 一律为字符串、非空、进程内唯一；坐标与形状一律为非负整数元组；`page_shape` 各维必须为正。

### 2.3 状态词

| 状态机 | 取值 | 含义 |
|---|---|---|
| PageVersion 生命周期 | `UNREGISTERED` / `LIVE` / `PENDING` / `RETIRING` / `RECLAIMING` / `RECLAIMED` | 见 §7.4 |
| Device 副本 | `UPLOADING` / `VALID` / `INVALID` / `RELEASED` | `UPLOADING` 期间同步读者必须等待上传 Event |
| Replica 有效性 | `VALID` / `INVALID` / `RELEASED` | `INVALID` 表示校验失败，不得再读 |

---

## 3. 不变量

以下不变量在任何里程碑都不得被破坏。每条给出强制点与验收编号。

| ID | 不变量 | 强制点 | 验收 |
|---|---|---|---|
| I-01 | 已发布 PageVersion 内容不可变；任何更新都产生新 PageVersion | `transaction.py` 提交路径、`PageVersion` 无 setter | C-05, C-08..C-12 |
| I-02 | 提交是单点切换：CAS 之前失败不得改变对象根；CAS 之后不得回退 | `ObjectStore.compare_and_swap_root`、`transaction.py:517-523` | C-13, C-14 |
| I-03 | Snapshot 存续期间读取固定版本；GC 不得回收其可达数据 | `Runtime.collect_garbage`、`SnapshotManager.active_manifest_ids` | C-06, C-07, C-24 |
| I-04 | 未提交的候选数据对外不可见，失败后必须回收 | `Transaction._commit_locked` 异常路径、`PackedStagingStore` | C-14, C-46 |
| I-05 | 预算只覆盖 GMMR 管理的分配；外部分配不在报告内 | `ResourceBudget`、各 stats 定义 | C-44 |
| I-06 | DevicePool 容量固定；分配由 generation 校验，释放后旧句柄失效 | `DevicePool._validate_buffer`、`_finalize_allocation_locked` | C-26, C-27 |
| I-07 | Device 副本只是缓存；逻辑 PageVersion 必须等 PageLease 与其登记 Event 全部完成后才可回收 | `PageDeviceLease.close`、`PageResidencyManager.retire_page_version`、`PageLifecycleManager._claim_reclamation_locked` | C-24, C-30, C-34 |
| I-08 | 同一 Runtime 同一时刻只准入一个计算任务；多个 Runtime 彼此独立 | `Runtime._execution_lock`、`Runtime.map/reduce/create_matrix` | C-44 |
| I-09 | 失败路径必须回滚；CAS 之后的清理失败只能记录，不得让调用方认为未发布 | `CommitResult.cleanup_errors` | C-14 |
| I-10 | 所有读接口返回调用方独占的副本，不得与存储别名 | `HostStore.read_page`、`DiskStore.read_page`、`MemoryHandle.read/iter_pages` | C-17, C-48 |
| I-11 | PageVersion 的 dtype / valid_region / 校验和必须与其内容一致，不一致按损坏处理 | `MemoryHandle._resolve_page_version`、`MemoryHandle.iter_pages`、`DiskStore.adopt_extent` | C-18 |
| I-12 | Host 缓存是 best-effort；权威数据在后备存储，缓存缺失/损坏必须可恢复 | `PageStore.read_page`、`PageCache` | C-17 |
| I-13 | 进程内原子发布 ≠ 崩溃持久化；M4 之前不得对外宣称后者 | 本规范 §8.4 | C-21 |
| I-14 | 预算不足必须显式失败，不得静默降级或部分发布 | `ResourceBudgetExceeded`、`StreamingPlanError`、`DeviceOutOfMemory` | C-44, C-46 |

**历史违反项：** 1.1.0 曾违反 I-05/I-12/I-14 三处（缓存兼容分支无法前进、元数据重复计数、`create_disk_replica` 未查容量），已在 1.1.1 修复并有回归用例。2.0 无已知违反项；若发现，按缺陷处理而不是修改不变量。

---

## 4. 公开 API 契约

### 4.1 稳定性分级

| 级别 | 范围 | 承诺 |
|---|---|---|
| **Stable** | `gmmr` 的 54 个名字 + `memt_stack.matrix_memory.adapters` 的 15 个名字，逐条列在 [`api_surface_v2.0.txt`](../../api_surface_v2.0.txt) | 2.x 内不删除、不改签名、不改语义；破坏性变更必须 3.0。每个名字必须有 API 参考条目，否则 CI 失败 |
| **Experimental** | `gmmr` 的 25 个名字（设备层、存储内部实现、`PageLifecycleManager`、`GroupStore`） | 可用于内核开发与调试；小版本可能调整，调整必须在 CHANGELOG 声明 |
| **Private** | 所有 `_` 前缀成员，以及 `PageInfo`、`PageFragment`、`PageResolver`、`ObjectRecord`（2.0 从 `__all__` 移出，仅可从子模块导入） | 无兼容承诺 |

分级规则（2.0 起生效）：

1. **返回类型不低于调用方**：Stable 方法返回的类型必须是 Stable。
2. **输入类型必须 Stable**：调用方不应被迫依赖 Experimental 类型来调用 Stable API。
3. **错误类型一律 Stable**：新增错误类型属于扩容，不算破坏。
4. **设备层默认 Experimental**：除被 Stable API 直接返回的类型外，不升级。
5. **纯内部辅助 Private**：不出现在任何 Stable/Experimental 签名里的类型移出 `__all__`。

`memt_stack.matrix_memory.__all__` 的任何增删必须同时改 `api_surface_v2.0.txt`；清单与 `__all__` 的差异由测试双向校验。

### 4.2 `Runtime`

| 接口 | 语义 |
|---|---|
| `Runtime.open(*, device="auto", budget=None, storage=None)` | 推荐入口。`auto` 选择 `cuda:0`（可用时）否则 `cpu`；自动创建并拥有 DevicePool；Host 工作集取 `(host_payload_bytes - pinned_bytes) // 2`。`storage` 为 `StorageConfig` 时进入持久模式（§8.4），默认仍是临时目录 |
| `Runtime(working_set_bytes=..., device_pool=..., owns_device_pool=..., budget=...)` | 低层入口，用于可复现对照；`budget=None` 时关闭受管模式（无 chunk 导入、无 Region 降级） |
| `create_matrix(descriptor_or_array, initial_data=None, *, chunks=None)` | 受管模式下按描述符或数组建矩阵；`chunks` 为 `(Region, array)` 且每项恰好一个逻辑 Page |
| `map(operation, *sources, destination=None, output_descriptor=None, execution="auto", tile_shape=None)` | 单次准入、单次原子发布；返回 `StreamingResult` |
| `reduce(source, reducer=None)` | 默认 `SumReducer`；返回 `StreamingReductionResult` |
| `delete_matrix(handle_or_object_id)` | 删除当前根；被 Snapshot/Lease 引用的数据继续有效 |
| `open_matrix(object_id)` | 取回句柄；不校验是否已删除以外的语义 |
| `attach_device_pool(pool, *, capacity_bytes=None, owns_pool=False)` | 挂接外部池；每个 Runtime 最多一个 |
| `begin_group(handles)` | 组提交入口，返回 `GroupHandle`。一次 CAS 发布全部成员根，或一个都不发布（§8.6） |
| `stats()` | 观测快照；只读，不触发回收 |
| `metrics()` | `stats()` 的扁平化字典，供日志与基准导出；只读 |
| `collect_garbage()` | 以当前根 + 活跃 Snapshot + 活跃组根为根做标记清除；结束前按 §8.7 评估 pack 压缩 |
| `close(*, wait=False)` | 有活跃 Snapshot / PageLease / 未完成创建时**不得**成功关闭 |

上下文管理器：`Runtime.__exit__` 调用 `close(wait=True)`；关闭失败不得覆盖 with 块内的原始异常。

### 4.3 `MemoryHandle`

`descriptor()`、`snapshot()`、`begin_transaction()`、`read(region=None, snapshot=None)`、`iter_pages(region=None, snapshot=None)`、`lease_page()`、`prefetch_device_page()`、`lease_device_page()`、`lease_device_page_async()`、`read_device_page()`、`evict_device_page()`、`close()`。

规则：

- 未显式传 `snapshot` 时，方法自行开启并在结束（或生成器耗尽/关闭）时关闭 Snapshot。
- 读取一律返回副本（I-10）；`iter_pages` 的每个 payload 由调用方拥有。
- 整矩阵 `read()` 在受管模式下必须先做 Host 窗口准入，超出则抛 `ResourceBudgetExceeded`，不得部分返回。

### 4.4 `Transaction`

`overwrite(data)`、`append(axis, data)`、`resize(shape, fill_value=0)`、`write(region, data)`、`write_sparse(coordinates, values)`、`relayout(descriptor)`、`read(region=None)`、`commit()`、`rollback()`。

规则：

- `write` 的 `data` 形状必须等于 Region 形状；稀疏坐标必须整型、(nnz, rank)、拒绝重复与越界。
- `append` 只改变一个轴，其余维必须一致；边界 Page 允许重建。
- `resize` 保持秩、保留交集、新增区域用 `fill_value` 填充；收缩时丢弃越界坐标的暂存内容。
- `relayout` 只允许改 `page_shape` 与 `layout`，`layout_epoch` 必须 +1；`shape`/`dtype` 变化必须用 `resize`/新建矩阵表达，否则 `ValueError`。旧 Snapshot 仍按旧分页可读。
- `commit()` 无变更时返回 `committed=False` 且不增加 generation。
- 上下文管理器在未提交时 `rollback()`。
- 提交成功后清理异常记录在 `CommitResult.cleanup_errors`，调用方**不得**因该字段非空而重试写操作。
- 构造期间若 Snapshot 已开而元数据查询失败，必须关闭 Snapshot，不得泄漏根。

### 4.5 `Snapshot`

`close()`；属性 `closed`、`manifest_id`、`generation`、`runtime_id`、`object_id`。关闭后任何读取必须抛 `SnapshotClosed`；跨 Runtime / 跨对象使用必须抛 `SnapshotObjectMismatch`。

### 4.6 执行器

**`StreamingExecutor`**（正确性基线，单 Stream）：`transform(sources, operation, *, destination=None, output_descriptor=None)`、`reduce(source, reducer=None)`。

**`OverlappedStreamingExecutor`**（固定双槽）：同样的两个入口；`reduce()` 明确降级为顺序路径。

算子协议（Experimental）：

- map：`process_tile(inputs, output, workspace, tile, stream) -> None`，必须写入 `output`；
- reduce：`consume_tile(input, workspace, tile, stream) -> Any`，并实现 `combine` / `finalize` / `initial`；
- 自定义算子不得分配未声明的整 Tile 临时区，否则有界保证失效（§5.3）。

### 4.7 设备层（Experimental）

`DevicePool`：`allocate/lease/acquire_lease/release/stats/reap/close/has_lease/has_allocation`；容量固定，首次适配 + 对齐；`DeviceOutOfMemory` 必须带 `requested/free/largest_free_block`。

`DeviceLease`：`view`、`copy_from_host_async`、`copy_to_host_async`、`use_on`、`record_stream`、`track_event`、`retain_until_complete`、`wait_on`、`synchronize`、`close(wait=)`。

`PinnedHostStagingPool`：固定槽数与槽大小；`acquire(timeout=)` 返回 `PinnedStagingLease`；Event 完成前槽位不得复用。

### 4.8 Residency（Experimental）

`PageResidencyManager`：`prefetch/ensure_resident/lease_page/lease_page_async/readback/evict/retire_page_version/stats/reap/close/allocate_workspace_buffer`。

`PageDeviceLease`：`view`（只读）、`use_on`、`wait_ready_on`、`synchronize`、`close(wait=)`；`UPLOADING` 期间同步读者必须先等待上传 Event。

### 4.9 错误模型

| 异常 | 触发条件 |
|---|---|
| `GMMRError` | 基类 |
| `ManifestNotFound` / `PageVersionNotFound` / `ObjectNotFound` / `ReplicaNotFound` | 身份不存在 |
| `DataUnavailable` | 无有效副本或后备文件缺失 |
| `DataCorruption` | 校验和/形状/几何/覆盖率不一致 |
| `SnapshotClosed` / `SnapshotObjectMismatch` / `RuntimeClosed` | 生命周期误用 |
| `ResourceBudgetExceeded` | 预算准入失败 |
| `TransactionConflict` | 基线根已变化 |
| `StreamingPlanError` / `StreamingExecutionError` | 计划不可行 / Tile 执行失败并已回滚 |
| `DevicePoolError` 子类 | 设备层容量、代际、事件、租约状态错误 |

约定：所有错误必须在**分配之前**（可行时）或**发布之前**抛出；已发布后的清理问题只进 `cleanup_errors`。

### 4.10 生命周期规则

- "谁创建谁关闭"：`Runtime.open` 创建的池由 Runtime 关闭；外部注入的池默认不由 Runtime 关闭。
- 关闭顺序：Snapshot → Transaction → PageLease/PageDeviceLease → DeviceBuffer → DevicePool → Runtime。
- `close()` 必须幂等；重复关闭不得抛错。
- 阻塞型关闭（`wait=True`）必须等待已登记 Event；非阻塞关闭只能请求释放。

### 4.11 已废弃用法

2.0 没有 `Deprecated` 符号，因此没有待移除的兼容别名。弃用流程仍然生效：任何将来标注 `Deprecated` 的 Stable 符号**必须**至少保留两个小版本，并在 CHANGELOG 给出替代写法（§10.4）。

### 4.12 分层与私有访问

跨模块私有访问已收敛到 `gmmr/_internal.py`：`host_window`、`build_map_plan`、`build_reduce_plan`、`check_metadata_room`、`check_storage_room`、`staged_store`、`executor_uses_cuda`。该模块不是公开 API；新增协作用点必须加在这里，不得在其他模块直接读 `_` 属性。

---

## 5. 预算合同

### 5.1 `ResourceBudget`

| 字段 | 默认 | 含义 |
|---|---|---|
| `device_bytes` | 16 MiB | DevicePool 总容量 |
| `host_payload_bytes` | 64 MiB | Host 侧 payload 总预算（= pinned + pageable） |
| `pinned_bytes` | 8 MiB | Pinned staging 子预算；必须小于 `host_payload_bytes` |
| `storage_bytes` | 16 GiB | 本地后备存储总容量（含候选区段） |
| `cached_metadata_entries` | 65,536 | 内存元数据条目上限 |

### 5.2 计量口径

| 资源 | 计入 | 不计入 | 超限行为 |
|---|---|---|---|
| DevicePool | 输入/输出/workspace 的常驻副本与在途缓冲，含对齐空隙 | CUDA context、模型权重、算子内部未声明分配 | `DeviceOutOfMemory` 或 `StreamingPlanError`（规划阶段） |
| Host payload | 缓存 Page、页片段、候选组装、区域 Tile 的 Host 缓冲 | 用户持有的数组、Python 对象开销 | `ResourceBudgetExceeded` |
| Pinned | staging 槽位 | 普通 pageable 内存 | `StreamingPlanError`（双槽预检） |
| 存储 | 已发布 Page、候选区段（含中间区段） | 用户自带文件 | `ResourceBudgetExceeded`，事务中止 |
| 元数据 | Manifest/Segment/PageVersion/PageMap 条目 | 字符串对象的 Python 开销 | `ResourceBudgetExceeded` |

### 5.3 有界性前提

有界保证只在以下条件成立时有效：

1. 算子只写入提供的输出 view，且只使用声明的 `workspace_bytes`；
2. 不绕过 `Runtime`/`DiskStore` 直接向 GPU/Host 分配；
3. 设备端保活由 `DeviceLease` 与其 Event 承担，不由 Python GC 承担。

### 5.4 计量口径的确认项

1.1.0 的三处计量缺陷（元数据条目重复计数、`create_disk_replica` 不查容量、pack 占用低估）已在 1.1.1 修复。2.0 的口径固定为：

| 口径 | 规则 |
|---|---|
| 元数据条目 | 只计 `PageVersion` + `Manifest` + `SegmentVersion` 条目，`PageMap` 条目不再单独计 |
| 存储字节 | 用 `disk_store.used_bytes`（含 pack 内中间区段），不得用"存活条目字节和"代替 |
| 非 packed 副本 | 写入前按 `capacity_bytes` 检查，超限抛 `ResourceBudgetExceeded` |

---

## 6. 执行模型

### 6.1 路径选择（受管模式）

```text
map(op, ...):
  1. execution 非法 → ValueError
  2. tile_shape 显式给出 或 输入/输出 page_shape 不一致 → Region 路径（仅内置 affine/add）
  3. execution == "overlapped" 或 (auto 且存在 CUDA 池) → 尝试双槽
     双槽计划失败：显式 overlapped 则报错；auto 则回退
  4. 顺序路径：计划失败则进入 Region 路径
```

**能力矩阵：**

| 场景 | 顺序 | 双槽 | Region | 状态 |
|---|---|---|---|---|
| 对齐完整 Page 的 unary map | ✓ | ✓ | — | 已实现 |
| 对齐完整 Page 的多输入 map | ✓ | ✓（≤2 输入，tile 内） | — | 已实现 |
| 不同分页布局的输入 | — | ✗ | ✓ | 已实现（仅 affine/add） |
| 单个逻辑 Page 大于 DevicePool | — | ✗ | ✓（子页 + 有界组装） | 已实现 |
| 分组 Tile（多 Page 合成一个 Tile） | — | ✗ | ✓ | 已实现 |
| 归约 | ✓ | 降级为顺序 | ✓（仅 SumReducer） | 已实现；确定性优先，见 §6.7 |
| 自定义算子 | ✓（协议） | ✓（协议） | ✗ | 已实现 |
| halo / 跨 Page 依赖 | ✓ | ✓（双槽窗口内） | — | 已实现（§6.6） |
| gather / 稀疏写入 / 流式 append | ✓ | — | — | 由 §13 的有界流接口提供，未接入自动分块 |
| 传输批次合并（多区间一次 DMA） | — | ✓ | — | 已实现（§8.7） |

### 6.2 Page 与 Tile

- 逻辑 Page 是版本映射与 COW 的单位；执行 Tile 是可调度单位；二者可以不等。
- 分组 Tile 的每个轴必须是 Page 尺寸的整数倍；否则 `StreamingPlanError`。
- 子页 Tile 允许任意正尺寸；输出按完整候选 Page 在有界 Host 窗口内组装。

### 6.3 双槽流水线

固定深度 2：H2D Stream → compute Stream → D2H Stream；同一时刻最多两份在途 Tile 上下文；第三个 Tile 启动前必须完成最老输出。提交仍是单次 Manifest CAS。

### 6.4 数值策略

- 输入/输出 dtype 可以不同；计算在公共 dtype 中进行，写回时只做一次收窄转换。
- 整数仿射保持低位、按 dtype 回绕；整数求和必须精确（不经过 float）。
- 浮点归约使用 float64（复数 float128/128 位实部）部分和，按 Page 顺序合并。
- 改变 Tile 形状、Stream 数或流水线深度不得改变声明的数值规则。

### 6.5 计划产物

`AccessPlan` 必须惰性生成 Tile（不物化全量列表），并给出：`tile_count`、`max_input_page_bytes`、`max_output_page_bytes`、`workspace_bytes`、`minimum_pool_bytes`、`pipeline_depth`。计划不可行必须在创建输出矩阵之前失败。

### 6.6 依赖型算子

算子**可以**在 `process_tile` 之外声明依赖：

```text
dependencies(tile) -> Sequence[Region]        # 该 Tile 需要的额外输入区域（halo / 邻居）
dependency_mode() -> "snapshot-input" | "previous-output"
```

规则：

1. 未实现这两个方法的算子等价于"无依赖"，行为与 1.x 一致。
2. Tile 的依赖闭包（额外 Region 字节 + 本 Tile 输入输出 + workspace）必须能在 `PageResidencyManager` 容量内完成，否则在创建输出矩阵**之前**抛 `StreamingPlanError`。
3. 依赖图必须无环；构建时发现环立即 `StreamingPlanError`，不得进入执行。
4. `dependency_mode="previous-output"` 只能用于双槽路径，且依赖必须落在双槽窗口内；窗口外一律拒绝。
5. 依赖读取只能来自执行开始时捕获的 Snapshot；跨矩阵依赖与跨 Tile 全局依赖不在本规范内。
6. 任一 Tile 失败时输出不发布、源不变（沿用 I-09）。

参考实现 `StencilOperation`：3×3 均值模板，声明 1 像素 halo，边界按 `constant/0` 截断；Tile 任一维小于 3 时计划阶段失败。`HaloRegion` 与 `DependencyInput` 是这条契约的公开载体。

### 6.7 归约的确定性优先

1. `reduce` 一律顺序执行，即使调用方使用 `OverlappedStreamingExecutor`。该方法不得因执行器不同而改变数值或 Tile 顺序。
2. 归约结果必须是 host 标量；部分和按 Page 顺序以 float64 合并（§6.4）。
3. 2.x 不提供乱序/异步合并选项：允许乱序就必须接受 float32 输入的最低几位发生变化，这与 §6.4 冲突。
4. 若将来以显式容差参数引入乱序合并，必须作为 3.0 特性，并在 `NumericalPolicy` 里声明 `rtol`/`atol`。

---

## 7. 并发与所有权

### 7.1 锁层级

| 锁 | 保护对象 | 规则 |
|---|---|---|
| `Runtime._execution_lock` | 一个运行时内的计算准入门 | 长临界区；不得在持有时等待用户回调 |
| `Runtime._metadata_lock` | Object/Manifest/PageVersion 元数据与发布 | 不得在里面做大块 I/O |
| `PageLifecycleManager._lock` | lease/pending/retiring 计数 | 回调在锁外执行 |
| `PageCache._lock` | Host 驻留表与字节计数 | 不得在里面调用可能阻塞的回收 |
| `DevicePool._lock` | 分配表、free ranges、lease、event | Event 查询/同步必须在锁外 |

锁顺序固定为：`_execution_lock` → `_metadata_lock` → 生命周期/缓存/设备锁。**禁止**反向获取。

### 7.2 保证

- 单 Runtime 多线程：一个计算任务与任意多个只读 Snapshot 读取可以并发；计算任务之间串行。
- 多 Runtime：完全独立，无共享全局状态。
- 所有 `close()` 幂等。
- GC 与提交并发时必须保持 I-02、I-03、I-07。

### 7.3 不保证

- 未加锁直接操作内部 store（`PageVersionStore` 等）的线程安全。
- 同一 DevicePool 上多个 Compute Stream 的调度顺序与公平性。
- Python 信号/中断期间的资源回收完整性（`BaseException` 路径只保证尽力而为）。
- `[已修复 1.2.0]` `stats()` 与 `MemoryHandle.descriptor()` 是弱一致读；需要强一致的场景必须先 `snapshot()`。

### 7.4 PageVersion 生命周期

```text
UNREGISTERED --register--> LIVE --retire--> RETIRING --最后一个 lease 关闭--> RECLAIMING --> (回收成功) 移除
                                          \--存在 pending--> 保持 RETIRING，由 GC 重试
PENDING：事务已登记但未发布；此时 GC 不得回收
DEFERRED：仍有活跃 lease 或 Event；记录 reclaim_callback，最后一次释放时执行
```

`retire_page_version` 返回 `RECLAIMED` / `DEFERRED` / `PENDING`；回收回调抛错时必须回退到 `RETIRING` 以便重试，不得静默丢弃。

### 7.5 Device 所有权

- `PageDeviceLease` 同时持有逻辑 PageLease 与物理 DeviceLease；只有当两者都释放且登记 Event 完成后，设备分配才可回收。
- Event 记录失败时必须走保守路径：设备级同步（`synchronize_device`）或保持分配隔离；不得直接释放。
- `PinnedStagingLease` 在上传 Event 完成前不得复用。

---

## 8. 存储与持久化

### 8.1 分层

| 层 | 角色 | 权威性 |
|---|---|---|
| `DiskStore` | 文件后备 | **权威**。已发布 Page 的完整内容 |
| `HostStore` + `PageCache` | 有界 LRU 缓存 | 可丢弃、可恢复 |
| `DevicePool` + Residency | 设备缓存 | 可丢弃；受 Lease/Event 保护 |

### 8.2 校验

- 校验算法：SHA-256，覆盖 Page payload 的全部字节。
- 写入时计算并记录；读取时按需校验，损坏的副本标 `INVALID` 并优先从后备恢复。
- Page 级读取复用按代次缓存的校验结果，避免全矩阵扫描时重复计算 SHA-256；缓存命中不影响 I-11 的判定。

### 8.3 候选区段与发布

- 每个暂存候选 Page 的 payload 只写入一次；提交时直接引用偏移与校验值，不重读、不复制。
- 发布校验：形状、dtype、校验和、偏移边界必须与 PageVersion 一致，否则 `DataCorruption`。
- 同一候选 Page 被反复改写会产生中间区段；最终只有最后一个内容被发布，中间区段随 pack 释放。
- pack 合并/压缩见 §8.7。

### 8.4 持久化边界

持久模式由 `Runtime.open(..., storage=StorageConfig(...))` 显式开启；默认路径仍是临时目录，**不得**让任何文档暗示默认具备崩溃一致性。

| 项 | 契约 |
|---|---|
| 目录布局 | 一个存储目录包含 journal 文件、`state.json` 检查点与数据 pack；目录带单写者锁，第二个写者得到 `StorageInUse` |
| 落盘顺序 | 提交锁内先复核事务基线（不一致即在写 journal 前拒绝），再写候选数据并 fsync（封包时同样 fsync，不能只覆盖仍打开的 writer），然后追加 journal 记录（含 CRC），最后原子切换内存根；失败事务不得留下可被恢复解释为已提交的根记录 |
| 检查点 | 记录数超过阈值时压缩 journal 为 `state.json`；压缩中崩溃时以 journal 为准重放；`state.json` 缺失、损坏与版本不兼容是三种不同状态，损坏或版本不兼容必须拒绝打开；提交之后的检查点失败不得让调用方认为提交失败，但必须把存储标记为不可继续写 |
| 恢复 | 只重放已提交记录，且首条重放记录必须紧接检查点序号，出现缺口即拒绝打开；尾部不完整或 CRC 失败的记录丢弃后必须把 journal 截断到最后一个有效记录的字节偏移（截断失败即 fail-closed），否则后续提交会被永久埋在损坏尾部之后；未被任何记录引用的数据文件按孤儿删除 |
| GC 与压缩 | 删除 PageVersion 之前必须先写 `drop` 记录；pack 压缩必须在新 pack fsync 之后、删除旧 pack 之前写新的 `page` 位置记录；任何情况下 journal 都不得指向已删除的文件 |
| 根操作顺序 | `delete_matrix()`、`begin_group()`、`GroupHandle.delete()` 一律先写 journal 再改内存，避免"调用方看到失败、重启后却成功"的双重结果 |
| 失败闭合 | 被引用的数据文件缺失或校验失败时抛 `StorageFailure`，不得静默重建 |
| 崩溃注入 | `fault_hook` 允许在 `before_journal_write`、`after_journal_fsync` 两处注入中断，两个注入点都必须有恢复用例 |
| 单写者 | 不承诺多进程并发写；跨机复制不在范围内 |

### 8.5 进程内原子性

单矩阵一次提交的可见性切换是原子的；跨对象的多笔提交各自独立，不构成组提交——需要跨对象原子性时用 §8.6 的组提交根。

### 8.6 组提交根

1. `Runtime.begin_group(handles)` 返回 `GroupHandle`；成员事务提交时冻结各自对象根，不立即发布。
2. `GroupTransaction.commit()` 用一个 CAS 发布全部成员的 `GroupRecord`：要么所有成员可见，要么一个都不可见。
3. 组根是 GC 的一等根；`GroupSnapshot` 在组根上提供跨成员的稳定读视图，`snapshot_for(object_id)` 返回该成员的冻结 Snapshot 供 `MemoryHandle.read(snapshot=...)` 使用。
4. 组内冲突（任一成员基线变化）必须整体失败并整体回滚，不得留下半发布状态；组根一经发布，任何后续 `rollback()` 都不得再回收已发布的 PageVersion 与 Manifest。
5. 组提交与单对象提交共享同一把元数据锁；单写者假设与 §8.4 相同。
6. `GroupRecord` 是真正不可变的：`members` 是只读映射，修改只能通过组 CAS 产生新记录。

### 8.7 数据传输与压缩

**TransferBatch。** 同方向、同 Stream、同 `DeviceBuffer`、区间相邻且单条 ≤ 1 MiB 的条目在 `submit()` 时合并为一次区间拷贝；批总量 ≤ `min(device_bytes/8, 64 MiB)`，超限在提交前 `ResourceBudgetExceeded`。合并只改变提交次数，不改变 `entries` 的逻辑身份：批是提交单位，不是事务单位，因此没有"部分成功"语义；提交失败的整批条目置 `FAILED` 且分配不得释放。

**重布局。** `Transaction.relayout(descriptor)` 只改分页与 `layout`，`layout_epoch` 必须 +1，逐页在有界窗口内重分页后随事务原子发布；旧 PageVersion 不改，旧 Snapshot 仍按旧分页可读。

**pack 压缩。** 在 `collect_garbage()` 末尾评估：`dead_bytes / pack.size > 0.5` 且 `dead_bytes > 4 MiB` 时合并活跃区段；需要 `2 × live_bytes` 的剩余空间，否则跳过并计入 `compaction_skipped`。压缩在锁内切换映射、在锁外读旧文件，旧 pack 在引用归零后删除；持久模式下先 fsync 新 pack 再写检查点，重启时未引用的新 pack 按孤儿清理。

---

## 9. 可观测性

四组报告必须自描述口径，不得让调用方猜测：

| 报告 | 必须说明 |
|---|---|
| `RuntimeStats` | 对象/Manifest/PageVersion/副本计数、Host 与磁盘字节、缓存命中、GC 次数、活跃 lease/pending/retiring |
| `DevicePoolStats` | 容量、已分配、峰值、碎片、free block 数、活跃 lease、在途 event、延迟释放量、对齐、后端、设备、关闭状态 |
| `DeviceResidencyStats` | 容量、驻留字节、峰值、上传/回读次数与字节、LRU 命中/淘汰、退休计数 |
| `StreamingExecutionReport` | 算子、Tile 数、输入/输出字节、workspace、最小池需求、峰值池占用、H2D/D2H 字节、staging 峰值、耗时、提交代次、`cleanup_errors`、候选/已发布 payload 字节 |

规则：报告只读、可重复获取、不触发回收；字段口径变化必须在 CHANGELOG 记录。`Runtime.metrics()` 把上述四组报告导出为扁平字典，供基准与日志使用；不引入常驻后台线程，也不提供回调注册。

---

## 10. 兼容性与发布

1. **语义化版本**：`MAJOR.MINOR.PATCH`。
2. **Stable API**：2.x 内只增不改不删；破坏性变更必须 3.0。
3. **Experimental API**：小版本可调整，但必须写 CHANGELOG 并给迁移示例。
4. **弃用**：标注 → 至少保留两个小版本 → 移除。2.0 没有待移除的弃用符号。
5. **版本单一来源**：`pyproject.toml` 的项目版本为唯一权威，通过 `dynamic = {attr = "memt_stack.matrix_memory.__version__"}` 从单一常量读取，不再存在第二处手写版本。
6. **发布产物**：sdist + wheel；Python 3.10–3.13；Windows 与 Linux；CPU 安装不依赖 torch，CUDA 通过可选依赖组安装。
7. **冻结清单**：`api_surface_v2.0.txt` 是公开面的唯一真值；`memt_stack.matrix_memory.__all__` 与 `memt_stack.matrix_memory.adapters.__all__` 的任何增删必须同时更新该文件并出现在 PR diff 中。

---

## 11. 验收

### 11.1 验收矩阵

每条能力在 [`Acceptance_Matrix.md`](Acceptance_Matrix.md) 有一行，包含：编号、能力、状态、实现位置、验证用例、目标里程碑。规范条款与矩阵行必须一一对应。

### 11.2 Definition of Done

一个里程碑只有同时满足以下条件才算完成：

1. 该里程碑涉及的规范条款全部有对应实现；
2. 每个新增/修改行为至少有一个回归测试，且失败路径有覆盖；
3. 验收矩阵对应行状态更新，并写明测试名；
4. 文档（规范、README、CHANGELOG）同步更新；
5. CI 在 Windows + Linux、Python 3.10–3.13 上全绿；
6. 无新增 `except Exception: pass`，无未记录的技术债。

### 11.3 环境矩阵

| 环境 | 用途 | 门禁 |
|---|---|---|
| CPU（`BytearrayDeviceBackend`） | 语义、记账、回滚、并发 | 必须全绿 |
| CUDA（真实 GPU） | 异步、pinned、Event、物理重叠 | 发布前必须跑通并记录；本地缺失时跳过，并在验收矩阵标 `⏳`（`cuda-pending`）而不是 ✅ |
| Windows / Linux | 文件语义、临时目录、路径 | 必须全绿 |

---

## 12. 决议登记与显式未承诺项

### 12.1 已决议问题

| 编号 | 决议 | 记录 |
|---|---|---|
| Q1 | 保留 `HostStore.create_host_replica` 作为 Experimental 原语，删除 `PageCache.read_if_resident` 的兼容分支 | M1–M8 设计记录（git 历史） |
| Q2 | 元数据按 `PageVersion + Manifest + SegmentVersion` 计数（§5.4） | 同上 |
| Q3 | `close()` 在仍有资源时抛错并保留，不引入 `closing` 延迟状态 | M1–M8 设计记录（git 历史） |
| Q4 | 持久化目录布局、journal 与检查点、恢复策略（§8.4） | M1–M8 设计记录（git 历史） |
| Q5 | 组提交 API 形状为 `Runtime.begin_group` + `GroupTransaction`（§8.6） | M1–M8 设计记录（git 历史） |
| Q6 | Transfer Batch 合并判据与批内失败隔离（§8.7） | M1–M8 设计记录（git 历史） |
| Q7 | 暴露 `Transaction.relayout(descriptor)`，`layout_epoch` +1（§8.7） | 同上 |
| Q8 | Adapter SPI 按收窄后的四件套落地（§14） | M1–M8 设计记录（git 历史） |
| Q9 | **不提供**异步/重叠 reduce；归约确定性优先（§6.7） | M1–M8 设计记录（git 历史） |
| Q10 | API 参考与英文文档由 docstring 抽取生成，手写只保留概念说明 | M1–M8 设计记录（git 历史） |

### 12.2 显式未承诺项

以下能力**没有**实现，也不在 2.x 的计划内。它们出现在验收矩阵时为 `➖`（已决定不做）或 `⏳`（环境缺失），不得写成"部分实现"：

| 项 | 状态 | 复评条件 |
|---|---|---|
| 异步/乱序归约 | `➖` | 需要 `NumericalPolicy` 显式容差，属 3.0 |
| 任意 DAG 依赖调度、跨矩阵依赖 | `➖` | 无排期 |
| 多进程并发写同一持久目录 | `➖` | 需要分布式协调，不在核心库 |
| 真实 CUDA 的池/Stream/Event 复验 | 已完成 | 2.0 发布前在 RTX 4060 Laptop（torch 2.0.1+cu118）上跑通 `tests/device/test_device_pool` 与 `tests/execution/test_streaming_overlap` |

---

## 13. 有界数据流

三个入口共享同一条约束：**读一块、写一块、只发布一次**。任一失败必须回滚，已发布内容不得部分可见。

| 入口 | 语义 | 预算约束 |
|---|---|---|
| `stream_gather(source, indices, *, axis=0, page_shape=None)` | 沿一个轴按索引 gather，返回新矩阵句柄 | 输出 Page 按页组装；单个输出 Page 必须能放进 Host 窗口，否则 `ResourceBudgetExceeded` |
| `SparseStreamWriter(handle, *, buffer_entries=65536)` | 分块累积 COO 更新后一次提交 | 缓冲条目上限固定；超出按块提交，坐标重复与越界在提交前拒绝 |
| `AppendStreamWriter(handle, axis, *, chunk_limit_bytes=1<<20)` | 沿一个轴分块追加后一次提交 | 每块 ≤ `chunk_limit_bytes`；失败时回滚并置 writer 为已关闭 |

共同规则：

1. 三者都通过事务发布，因此沿用 I-02/I-04/I-09。
2. 失败后 writer 不可复用（`AppendStreamWriter` 关闭后再次写入必须报错），避免"部分写入后继续追加"。
3. 它们不接入 `StreamingExecutor` 的自动分块；需要混合计算时由调用方先 gather/append 再 map。
4. 报告的字节数计入 `candidate_payload_bytes` / `published_payload_bytes`，口径与 §9 一致。

---

## 14. 适配器 SPI

### 14.1 契约

适配器通过四个声明对象接入，核心库不认识任何具体记忆算法：

| 对象 | 职责 |
|---|---|
| `MemoryDescriptor` | 记忆形态：`name`、`dtype`、`shape`、`page_shape_candidates`、`update_modes` |
| `OperatorDescriptor` | 算子：`name`、`kind`（map/reduce/update）、`input_count`、`factory`、`decomposition`、`numerical`、`resource` |
| `DecompositionPolicy` | `tile_shape(descriptor, budget)` 与 `dependencies(tile)` |
| `NumericalPolicy` / `ResourceProfile` | 公共 dtype、累加 dtype、容差；`workspace_bytes` 上界与 `max_tile_bytes` |

约束：

1. `resource.workspace_bytes` 必须返回上界，禁止返回动态值；否则有界性（§5.3）失效。
2. `factory()` 必须返回实现 `process_tile`（map/update）或 `consume_tile`（reduce）的对象。
3. 适配器不得访问 `memt_stack.matrix_memory._internal` 或任何 `_` 前缀成员。
4. 核心库不导入任何适配器模块；`memt_stack.matrix_memory.__init__` 不加载入口点。

### 14.2 发现与验收

- 入口点组：`memt_stack.matrix_memory.adapters`（常量 `ENTRY_POINT_GROUP`）。
- `load(name)` 导入并实例化；入口点损坏必须抛 `AdapterLoadError`，消息含入口点名与原始异常，不得静默跳过。
- `registry()` 返回已安装适配器清单（`AdapterInfo`）。
- 发布门槛：适配器必须通过 `python -m memt_stack.matrix_memory.adapters.conformance --adapter <name>` 的 10 项检查（description、read_write、map、reduce、decomposition、update_modes、snapshot_stability、budget、failure_rollback、no_hidden_allocations）。
- 仓库内保留纯 NumPy 的 `ReferenceAdapter` 保证套件本身可用；真实 MemT 适配器独立发行（`gmmr_memt`），其数值对照与 4 GiB / 1 GiB 端到端记录由该发行版负责。

### 14.3 2.0 实现范围（明确未接线部分）

四个声明对象、入口点发现与 10 项 conformance 已在 2.0 落地；但 `Runtime.map()` / `Runtime.reduce()` 的入口是 `StreamingOperation`，**不会**读取 `OperatorDescriptor`/`DecompositionPolicy` 自动生成执行计划。适配器当前是"描述 + 验收"层，声明到执行器的自动接线不属于 2.0 的 Stable 承诺。

---

## 15. 2.0 变更与迁移

2.0 是唯一一次允许破坏性变更的版本，清单与替代写法见
[`docs/guides/migrating-to-2.0.md`](../../guides/migrating-to-2.0.md)。

| 变更 | 影响 | 替代 |
|---|---|---|
| `PageInfo`、`PageFragment`、`PageResolver`、`ObjectRecord` 移出 `__all__` | `from memt_stack.matrix_memory import PageInfo` 失败 | 改从 `memt_stack.matrix_memory.core.page_resolver` / `memt_stack.matrix_memory.storage.metadata_store` 导入 |
| 稳定性分级重排（Stable 54 + adapters 15 / Experimental 25） | 依赖"未登记即 Experimental"假设的代码需重新核对 | 按 §4.1 与冻结清单核对 |
| `memt_stack.matrix_memory.adapters` 由 Experimental 升 Stable | 无破坏，承诺增强 | — |
| 归约顺序语义写实（§6.7） | 期望 Overlapped 加速 reduce 的代码得不到加速 | 用 `map` + `SumReducer` 分工，或用 `stream_gather` 预取 |

除此之外没有其他破坏性变更：2.0 不重命名符号、不引入兼容别名层。
