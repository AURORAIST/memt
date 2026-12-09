# U1 — Completion Envelope 实施任务书（首个增量）
日期：2026-12-09
状态：源码审查与实施交接，未修改 GMMR 源码、未运行测试。U0 环境/GPU 验收仍是前置 gate。
规范：V3.4_UNIFIED_EXECUTION_PROTOCOL_CN.md、U0_BASELINE_AUDIT_CN.md。
目标：GMMR core @ fa4101d8c294612961d3e0fab36cdd8f18b3cfa7；服务集成分支 integration/v3.4-unified。
不引入 SQLite、SQL server、新 allocator 或新日志系统。本增量为 D0 LIVE，D1 留 U5。

## 1. 与主流推理系统对照
vLLM BlockPool 维护 block/hash/free queue；SGLang Radix/HiRadixTree 维护前缀、引用和分层位置，L3 使用可选文件或外部存储。两者的核心缓存管理不要求 SQL 数据库。第三方辅助组件可能有数据库依赖，不能推断整个生态完全无数据库。
- https://docs.vllm.ai/en/latest/api/vllm/v1/core/block_pool/
- https://docs.vllm.ai/en/latest/features/kv_offloading_usage/
- https://docs.sglang.io/docs/advanced_features/hicache_design
- https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py
GMMR 保留已有 PageVersion/Manifest/Journal/Checkpoint。KV 可重建的缓存与不可轻易重建的可变状态不能混为一谈；需要事务不意味着需要 SQL。U5 先验证能否扩展 GMMR Journal 为唯一会话提交目录；SQLite 仅作为备选而非既定依赖。

## 2. 已核对的真实实现
| 文件 | 证据 | 缺口 |
|---|---|---|
| gmmr/planning/update_admission.py | preflight 遍历合法 changed tile，计算最大输入/输出/workspace/minimum_pool_bytes；docstring 明确只读 | 不预留整个事务的 backing |
| gmmr/execution/page_output_pipeline.py | _admit 使用对齐、scratch、双槽与 pinned/pageable 估计检查总预算 | 未锁定实际 extents；双槽超限目前会拒绝 |
| gmmr/storage/storage.py | DiskStore.append_to_pack 在 _pack_lock 内检查 used_bytes+length | 单次写检查，不隔离不同事务的剩余承诺；逻辑 budget 不等于 filesystem allocation |
| gmmr/storage/staging.py | PackedStagingStore.put 追加 extent；used_bytes 仅最新 item，disk_bytes 为 pack 长度 | 重写保留旧 extent；必须限制写入次数并计真实 pack |
| gmmr/core/transaction.py | base snapshot、staged pages、stage_update、COT、CAS | 缺少贯穿事务的 reservation identity |
| gmmr/core/runtime.py | _try_reserve_planning_entries / _release_planning_entries 已在 metadata lock 下实现短期规划额度 | 复用其模式，区别临时 planner 与全事务 metadata upper bound |
| gmmr/device/device_pool.py | allocate / DeviceBuffer / 实际 extents / generation | 复用 allocator；验证受保护 W，不另造 pool |
| gmmr/core/budget.py | device_bytes、host_payload_bytes、pinned_bytes、storage_bytes、cached_metadata_entries | pinned 是 Host 子集，不能加两次 |

## 3. 首个增量：后备容量承诺
先支持固定 geometry、独立 full-page output、一次写入每目标页的 D0 bounded path。复用 UpdateCompiler 与 UpdateAdmission 识别 MERGE/PRODUCE，未修改的 COW 共享页不计新 payload。尾页按真实 valid region 的编码字节数，不按满页猜测。重复坐标在此严格模式拒绝；后续才支持声明最大写次数的多阶段更新。既有 API 保持兼容，不把 legacy 路径声称为 strict。
Admission 计算每个 pool 的需求向量，包括实际 pack payload、必要 metadata、Host staging 与 W 几何。先完成 payload reservation 单测，再接 metadata/Host/W；这些条件全部满足前不得宣称整个 Completion Envelope 已实现。

目标接口（建议名）：
```python
reservation = disk_store.try_reserve_payload(transaction_id, upper_bytes)
extent = disk_store.append_to_pack(pack, array, reservation=reservation)
disk_store.release_unused(reservation)
```
在 DiskStore 现有 _pack_lock 内维护唯一 reservation token，绑定 runtime/store epoch、transaction、pack ownership、remaining。所有入口（append、普通写、compaction、迁移等）核查是否会消耗相同预算；未携 token 的路径只能用未承诺余量。禁止只给 append 新增检查而留下旁路。pack adoption 不重复收费，删除 extents 不提前返还 pack bytes。

账本 A=当前已计入占用，R=尚未写入的承诺，Q=隔离占用（与 A 互斥）。
A+R+Q<=B；reserve 增 R；成功 append 将实际写入字节 R->A；close/commit/abort 只退未消费 R；物理释放按 pack 生命周期确认。失败短写必须先验证 truncate/实际文件状态；无法确认则隔离，保留 charge，停止相关新分配。所有补偿幂等，不重复退回。
第一版仅保证受管 storage budget，不能保证 OS 剩余空间。真实文件系统承诺需要可兑现的 extent 预分配等方式；预分配文件长度、已分配块、有效写入长度须分离，不能简单 ftruncate 后继续从 EOF append。若后备不支持真实保证，标注 logical-budget-only，不称 strict physical completion。物理 ENOSPC/I/O 错误继续走安全 abort/unknown。

## 4. 后续增量（同一 U1，不新增设计版本）
1. 复用 planning metadata 预留模式，定义可兑现的 transaction metadata upper bound，区分临时、已物化和释放。禁止借用未来 GC；若上界未知则拒绝严格准入。
2. 使用既有 DevicePool/lease 形成受保护的最小单槽 W，按真实对齐、碎片、pinned/pageable 预算验证。既有双槽只在可选资源足够时启用；如果现有 executor 不能降到单槽，优先复用 sequential 路径而非假装双槽自动降级。跨 grant 不持有 W 等待额度。
3. COT：W 输出不直接成为永久驻留；仅来自 O 的真实 allocation 且有有效后备、fence 后才允许 adoption；失败回退必要路径。
4. 接入 transaction lifecycle：完整 E 准入后才开始执行；合法 plan digest 与 reservation 绑定。扩展 partial/sparse/append/resize/relayout，逐模式证明实际物化上界。先不实现任意多阶段/私有 staged read 或混合 owner batch。
5. 与 U2 对接不透明 token/receipt；M1 不引入租户公平规则。M2 账本不再对同一 allocation 重复物理扣费。

## 5. 最小构造反例
已扣除旧状态等占用后，后备剩余 384 MiB，A/B 各需额外 256 MiB candidate。普通逐次检查允许 A/B 各写入 192 MiB，随后两个都无剩余空间；这不是已测死锁（可 abort），而是可避免的失败工作。完整承诺先给 A 256 MiB，B 不满足则等待；A 提交后必须实际释放旧数据/未用额度，才重新检查 B。不能假设 A commit 一定释放 256 MiB。

## 6. 验收任务
- 小预算 CPU unit：两个事务并发预留原子性、超额拒绝、未持 token 写入受限、部分写入/异常/乱序 close、重复 release、wrong owner/store、COW adoption、pack 重写与 discard、compaction 旁路。
- independent oracle 核对每次 A/R/Q 转移及磁盘/allocator 实际值；注入短写、truncate/cleanup failure；不把逻辑释放当物理释放。
- metadata 与 W 补齐后：真实分配、碎片、第二槽不足回退、COT 保留不侵占 W、失败后正常事务仍可运行。
- 既有 tests 全量回归；真实 CUDA 1 GiB DevicePool/4 GiB 独立矩阵与第二 tile 故障，数值独立 oracle，列出实际预算、Host/pinned/SSD、日志和环境。不得继承历史 GPU 结果为当前结果。
- 前置 U0 实际环境与回归尚未确认；代码 Agent 从锁定 core 建独立实施分支，先提交 payload reservation 最小增量及测试，再按 §4 推进。MemT 服务分支不复制 core allocator。记录 SHA、diff、命令、结果、skip 与限制。没有真实物理 E/W 证据不宣布 U1 完成。
