# GMMR 验收矩阵

对应规范：[`MatrixMemory_Specification_v2.0.md`](MatrixMemory_Specification_v2.0.md)。每一行是一项可独立验收的能力；规范条款与本表行必须一一对应。历史版本的矩阵与规范保存在 git 历史中，仓库只保留当前生效的 v2.0 契约。

**状态图例**

| 标记 | 含义 |
|---|---|
| ✅ | 已实现且有回归测试覆盖 |
| 🟡 | 已实现但验证受限（如仅 CPU 参考后端、或依赖真实 GPU 未复验） |
| ⚠️ | 已实现但存在已知缺陷或语义风险，已列入里程碑 |
| ❌ | 未实现 |
| ➖ | **已决定不做**，必须附判据与复评条件（2.0 新增） |
| ⏳ | **环境缺失**（`cuda-pending`），必须附申请记录与待测用例（2.0 新增） |

`➖` 与 `⏳` 不计入"未完成"；但没有理由与复评条件的 `➖`/`⏳` 一律按 `❌` 处理。

**验证列**：`文件.测试名`；仅写文件名表示该文件内有多条相关用例。

---

## L. 逻辑模型

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-01 | rank-N 描述符与布局校验 | ✅ | `gmmr/core/descriptor.py` | `test_metadata_pages.test_reject_invalid_descriptor` | — |
| C-02 | Page 网格与边界 Page 有效区域 | ✅ | `gmmr/core/descriptor.py`、`page_resolver.py` | `test_metadata_pages.test_boundary_page_valid_region` | — |
| C-03 | Region 校验（秩、越界、拒绝 strided） | ✅ | `gmmr/core/region.py` | `test_metadata_pages.test_reject_strided_region` | — |
| C-04 | PageResolver 枚举与惰性跨页解析 | ✅ | `gmmr/core/page_resolver.py` | `test_metadata_pages.test_iter_resolve_matches_materialized_resolve_lazily` | — |
| C-05 | PageMap 不可变、排序、二分查找、重复拒绝 | ✅ | `gmmr/core/metadata.py` | `test_metadata_pages.test_page_map_binary_search_lookup_after_sorting` | — |
| C-06 | 元数据对象构造校验 | ✅ | `gmmr/core/metadata.py` | `test_metadata_pages.test_metadata_objects_validate` | — |

## V. 版本与快照

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-07 | PageVersion / SegmentVersion / Manifest 发布 | ✅ | `gmmr/core/metadata.py`、`metadata_store.py` | `test_storage_snapshot` | — |
| C-08 | Snapshot 固定版本与关闭拒绝 | ✅ | `gmmr/core/snapshot.py` | `test_storage_snapshot.test_snapshot_pins_manifest_until_closed` | — |
| C-09 | 跨 Runtime / 跨对象 Snapshot 拒绝 | ✅ | `gmmr/core/runtime.py` | `test_storage_snapshot.test_snapshot_from_another_object_rejected` | — |
| C-10 | 换根后旧 Snapshot 仍可读 | ✅ | `gmmr/core/runtime.py` | `test_storage_snapshot.test_old_snapshot_reads_its_manifest_after_root_switch` | — |

## T. 事务

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-11 | 全量覆盖 + 旧 Snapshot 隔离 | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_full_overwrite_and_old_snapshot_isolation` | — |
| C-12 | append（多轴、边界 Page 重建、零长轴） | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_append_axis0_rebuilds_partial_boundary_page` | — |
| C-13 | resize（收缩/扩张/保留交集） | ✅ | `gmmr/core/transaction.py` | `test_standalone_runtime.test_resize_shrink_then_grow_does_not_resurrect_discarded_cells` | — |
| C-14 | 稠密 Region 写入 | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_cross_page_partial_update` | — |
| C-15 | 稀疏坐标写入与重复/越界拒绝 | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_rank3_sparse_scatter_updates_arbitrary_points` | — |
| C-16 | 提交冲突检测（CAS） | ✅ | `gmmr/storage/metadata_store.py`、`transaction.py` | `test_transactions.test_conflicting_transactions_second_commit_aborts_cleanly` | — |
| C-17 | 提交前失败回滚并保留旧根 | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_failed_commit_cleans_private_pages_and_keeps_root` | — |
| C-18 | CAS 后清理异常只记录 | ✅ | `gmmr/core/transaction.py` | `test_streaming_correctness.test_cleanup_error_after_cas_keeps_the_commit_result` | — |
| C-19 | 无变更提交不产生新 generation | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_noop_commit_does_not_create_generation` | — |
| C-20 | 随机组合更新对照 NumPy | ✅ | `gmmr/core/transaction.py` | `test_transactions.test_randomized_composed_updates_match_numpy_reference` | — |
| C-21 | 事务构造期 Snapshot 泄漏 | ✅ | `gmmr/core/transaction.py` | `test_publication.test_transaction_constructor_failure_does_not_leak_snapshot` | M2 |

## S. 存储与发布

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-22 | 磁盘后备与临时目录清理 | ✅ | `gmmr/storage/storage.py` | `test_working_set.test_runtime_close_removes_temporary_backing_files` | — |
| C-23 | Host LRU 有界驻留与逐页恢复 | ✅ | `gmmr/storage/storage.py` | `test_working_set.test_large_matrix_is_backed_by_disk_and_host_cache_stays_bounded` | — |
| C-24 | 校验和发现后备损坏 | ✅ | `gmmr/storage/storage.py` | `test_working_set.test_backing_checksum_detects_corrupted_page_after_eviction` | — |
| C-25 | 缓存缺失/无效时从后备恢复 | ✅ | `gmmr/storage/storage.py` | `test_storage_snapshot.test_missing_host_replica_recovers_from_backing_store` | — |
| C-26 | packed 候选发布（payload 只写一次、不重读） | ✅ | `gmmr/storage/staging.py`、`storage.py`、`transaction.py` | `test_standalone_runtime.test_packed_commit_adopts_extents_without_rereading_or_copying_output` | — |
| C-27 | PageCache 在全部 pin 时不提供服务且不前进 | ✅ | `gmmr/storage/storage.py` | `test_stability.test_external_host_replica_is_not_served_by_cache`、`test_insert_gives_up_when_everything_is_pinned` | M1 |
| C-28 | 非 packed 路径检查存储容量 | ✅ | `gmmr/storage/storage.py` | `test_stability.test_disk_replica_respects_storage_capacity` | M1 |
| C-29 | staging 报告真实磁盘占用（含中间区段） | ✅ | `gmmr/storage/staging.py`、`gmmr/execution/streaming.py` | `test_stability.test_staging_disk_bytes_includes_intermediate_extents` | M1 |
| C-30 | pack 合并/压缩回收 | ✅ | `gmmr/storage/storage.py`（`DiskStore.compact`） | `test_data_movement.CompactionTests` | M6 |
| C-77 | Page 重布局（`relayout` + `layout_epoch`） | ✅ | `gmmr/core/transaction.py`（`Transaction.relayout`） | `test_data_movement.RelayoutTests` | M6 |
| C-31 | 崩溃持久化与重启恢复 | ✅ | `gmmr/storage/durability.py`、`gmmr/core/runtime.py` | `test_durability.DurabilityTestCase` 及子类 | M4 |

## P. 生命周期

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-32 | PageLease 阻止淘汰与回收 | ✅ | `gmmr/core/lifecycle.py` | `test_page_lifecycle.test_page_lease_prevents_lru_eviction` | — |
| C-33 | 未发布 PageVersion 的 pending 保护 | ✅ | `gmmr/core/lifecycle.py` | `test_page_lifecycle.test_pending_page_version_is_not_collected_before_publication_or_abort` | — |
| C-34 | Snapshot-aware GC 与延迟回收 | ✅ | `gmmr/core/runtime.py`、`lifecycle.py` | `test_page_lifecycle.test_snapshot_is_a_gc_root_until_closed` | — |
| C-35 | 回收失败可重试且不泄漏 lease | ✅ | `gmmr/core/lifecycle.py` | `test_page_lifecycle.test_reclamation_failure_is_retryable_without_leaking_a_lease` | — |
| C-36 | GC 与提交并发安全 | ✅ | `gmmr/core/runtime.py` | `test_page_lifecycle.test_concurrent_gc_and_commit_preserve_published_data` | — |

## D. 设备层

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-37 | 固定容量池、对齐、碎片与 OOM 报告 | ✅ | `gmmr/device/device_pool.py` | `test_device_pool.test_fragmentation_is_reported_and_contiguous_oom_is_explicit` | — |
| C-38 | 分配 generation 校验与旧句柄失效 | ✅ | `gmmr/device/device_pool.py` | `test_device_pool.test_generation_changes_when_offset_is_reused` | — |
| C-39 | DeviceLease、多 Event、延迟释放 | ✅ | `gmmr/device/device_lease.py` | `test_device_lease.test_buffer_release_is_deferred_until_all_stream_events_complete` | — |
| C-40 | Event 记录/查询失败走保守同步 | ✅ | `gmmr/device/device_pool.py`、`device_lease.py` | `test_device_lease.test_event_record_failure_uses_conservative_device_sync_before_release` | — |
| C-41 | Pinned staging 固定槽与复用 | ✅ | `gmmr/device/pinned_staging.py` | `test_streaming_overlap.test_staging_pool_is_fixed_capacity_and_reuses_slots` | — |
| C-42 | 真实 CUDA 池、Stream、Event | ✅ | `gmmr/device/device_pool.py` | `test_device_pool`（21 用例，CUDA 环境全通过）；`python -m memt_stack.matrix_memory --device cuda:0` | M8（RTX 4060 Laptop + torch 2.0.1+cu118） |

## R. 设备驻留

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-43 | 同步 prefetch / readback / evict | ✅ | `gmmr/device/residency.py` | `test_page_residency.test_prefetch_readback_and_replica_mapping` | — |
| C-44 | 异步上传 `UPLOADING → VALID` 与 Event 保活 | ✅ | `gmmr/device/residency.py` | `test_page_residency`、`test_streaming_overlap` | — |
| C-45 | 设备 LRU 淘汰与从后备重载 | ✅ | `gmmr/device/residency.py` | `test_page_residency.test_lru_evicts_oldest_unleased_replica_and_reloads_from_backing` | — |
| C-46 | 与 GC 联动的副本退休 | ✅ | `gmmr/device/residency.py`、`runtime.py` | `test_page_residency.test_gc_retirement_invalidates_device_replica_without_active_leases` | — |
| C-47 | 并发 prefetch 只产生一个副本 | ✅ | `gmmr/device/residency.py` | `test_page_residency.test_concurrent_prefetch_of_same_page_creates_one_replica` | — |

## E. 执行

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-48 | 惰性 AccessPlan 与对齐字节记账 | ✅ | `gmmr/execution/streaming.py` | `test_streaming_sequential.test_alignment_gap_is_included_in_minimum_pool_requirement` | — |
| C-49 | 顺序流式 map/reduce 与事务写回 | ✅ | `gmmr/execution/streaming.py` | `test_streaming_sequential` | — |
| C-50 | 双槽 H2D/compute/D2H 流水线 | ✅ | `gmmr/execution/overlap.py` | `test_streaming_overlap`（12 用例）+ `test_standalone_runtime` 的 `assertTrue(report.overlap_enabled)` | M8（同上环境，重叠标志在 GPU 上为真） |
| C-51 | reduce 显式降级为顺序路径 | ✅ | `gmmr/execution/overlap.py` | `test_streaming_overlap` | — |
| C-52 | Region 执行：Page>pool、混合布局、分组 Tile | ✅ | `gmmr/core/region_execution.py` | `test_standalone_runtime.test_single_page_larger_than_pool_splits_without_staging_rewrites` | — |
| C-53 | 自定义算子协议（process_tile/consume_tile） | ✅ | `gmmr/execution/streaming.py` | `test_streaming_sequential.test_custom_operation_workspace_is_allocated_from_device_pool` | — |
| C-54a | halo／跨 Page 依赖 | ✅ | `gmmr/execution/streaming.py`（`dependencies` 契约、`HaloRegion`、`StencilOperation`） | `test_data_movement.DependencyOperatorTests` | M6 |
| C-54b | gather | ✅ | `gmmr/execution/streams.py`（`stream_gather`） | `test_data_streams.StreamGatherTests` | M7 |
| C-54c | 稀疏流式更新 | ✅ | `gmmr/execution/streams.py`（`SparseStreamWriter`） | `test_data_streams.SparseStreamWriterTests` | M7 |
| C-54d | 流式 append | ✅ | `gmmr/execution/streams.py`（`AppendStreamWriter`） | `test_data_streams.AppendStreamWriterTests` | M7 |
| C-55 | Transfer Batch 多区间合并提交 | ✅ | `gmmr/execution/transfer.py`（`TransferBatch`） | `test_data_movement.TransferBatchTests` | M6 |
| C-56 | 异步/重叠 reduce | ➖ | `gmmr/execution/overlap.py`（显式顺序路径） | `test_api_freeze.ReduceContractTests.test_reduce_stays_sequential` | M8（Q9：不做；判据见规范 §6.7，复评条件为 3.0 引入显式容差的乱序合并） |

## A. 独立 API

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-57 | `Runtime.open` + 预算自动规划 | ✅ | `gmmr/core/runtime.py`、`managed.py` | `test_standalone_runtime` | — |
| C-58 | 分块导入（任意顺序、全覆盖校验、重复拒绝） | ✅ | `gmmr/core/managed.py` | `test_standalone_runtime.test_import_chunks_requires_full_coverage_and_accepts_out_of_order_pages` | — |
| C-59 | 存储与元数据准入、冲突保持已发布数据 | ✅ | `gmmr/core/runtime.py` | `test_standalone_runtime.test_storage_quota_and_commit_conflict_preserve_published_data` | — |
| C-60 | 整矩阵读取的 Host 窗口准入 | ✅ | `gmmr/core/runtime.py` | `test_standalone_runtime.test_large_read_requires_iterator_and_pack_checksum_is_checked` | — |
| C-61 | 删除对象与保留 Snapshot 数据 | ✅ | `gmmr/core/runtime.py` | `test_page_lifecycle` | — |
| C-62 | 元数据预算按身份计数一次 | ✅ | `gmmr/core/runtime.py` | `test_stability.test_metadata_budget_counts_each_identity_once` | M1 |
| C-63 | `close()` 一次性报告阻塞项，`__exit__` 不掩盖原始异常 | ✅ | `gmmr/core/runtime.py`、`gmmr/errors.py` | `test_publication.RuntimeCloseTests` | M2 |
| C-64 | `iter_pages` 生成器持有 Snapshot 至耗尽 | ✅ | `gmmr/core/runtime.py` | `test_working_set.test_iter_pages_holds_snapshot_until_generator_finishes` | 文档说明 |
| C-65 | 多对象统一发布根 | ✅ | `gmmr/core/group.py`、`gmmr/storage/metadata_store.py`（`GroupRecord`） | `test_group_commit` | M5 |

## AD. 算法适配器

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-66 | MemoryAdapter SPI（Contract/Operator/Decomposition/Numerical） | ✅ | `gmmr/adapters/contract.py`、`registry.py` | `test_adapters.ContractValidationTests`、`RegistryTests` | M7 |
| C-67 | MemT 参考适配器与端到端验收 | ✅ | `gmmr/adapters/reference.py`、`tests/adapters/examples/memt_reference.py`、`conformance.py` | `test_adapters.ReferenceConformanceTests` | M7 |

## G. 工程与发布

| ID | 能力 | 状态 | 实现位置 | 验证 | 里程碑 |
|---|---|---|---|---|---|
| C-68 | 版本控制历史 | ✅ | `.git` | 初始提交 | M0 |
| C-69 | Apache-2.0 LICENSE 与社区文件 | ✅ | `LICENSE`、`NOTICE`、`CONTRIBUTING.md`、`SECURITY.md` | — | M0 |
| C-70 | CI（Windows/Linux × Py3.10–3.13） | 🟡 | `.github/workflows/ci.yml` | 矩阵与四个 job 已配置；本地等价步骤在 Windows py3.12/py3.13 全绿，GitHub Actions 首跑待推送远端 | M2 |
| C-71 | lint / 覆盖率门禁 | ✅ | `.github/workflows/ci.yml`、`pyproject.toml` | pyflakes + compileall + `coverage run`/`report`（`fail_under = 85`，当前基线 86%） | M2 |
| C-72 | PyPI 元数据、可选 CUDA 依赖、入口点 | ✅ | `pyproject.toml`、`gmmr/py.typed` | 构建元数据已配置；PyPI 发布待执行 | M2 |
| C-73 | 版本号单一来源 | ✅ | `gmmr/__init__.py`、`pyproject.toml` | `test_publication.test_version_is_single_sourced` | M2 |
| C-74 | API 参考与英文文档 | ✅ | `mkdocs.yml`、`docs/api.md`、`README.en.md` | `mkdocs build --strict` 无警告通过；CI `docs` job 固化 | M2 |
| C-75 | 文档与实现一致（状态、版本、路径） | ✅ | `MILESTONE_STATUS.md`、`VALIDATION.md`、`README.md` | 版本、测试数、能力表已校正 | M2 |
| C-76 | 可复现的硬件基准记录 | ✅ | `benchmarks/` | `benchmarks/results/2026-12-06-scan-cpu-16mib.json` | M3 |

---

## 汇总

| 状态 | 数量 | 编号 |
|---|---:|---|
| ✅ | 76 | C-01…C-29、C-30、C-31、C-32…C-42、C-43…C-55（含 C-54a…d）、C-57…C-67、C-68、C-69、C-71…C-74、C-75…C-77 |
| 🟡 | 1 | C-70 |
| ⚠️ | 0 | — |
| ❌ | 0 | — |
| ➖ | 1 | C-56（Q9：不做异步 reduce；复评条件为 3.0 引入显式容差） |
| ⏳ | 0 | — |

> 汇总口径：⚠️、🟡、❌ 视为"未完成"，必须在里程碑关闭；`➖` 表示已评估并决定不做，`⏳` 表示环境缺失，两者都必须附理由与复评条件，否则按 `❌` 处理。`C-70` 是唯一依赖外部环境（远端 CI 首跑）的 🟡 项。`C-54` 已拆分为 C-54a（halo）／C-54b（gather）／C-54c（稀疏流式）／C-54d（流式 append）并逐项关闭；`C-56` 的处理见 M8 设计 §5。
