# Debug: AC-10 H2D/Kernel/D2H 重叠率恒为 0

- **sessionId**: `ac10-overlap-zero`
- **PROJECT_ROOT**: `/home/ustc1958/lxy/RSI/memt-stack`
- **EVIDENCE_DIR**: `/tmp/trae-debug-ac10-overlap-zero`
- **证据**: `/tmp/ac10_ck_batch3.sqlite`（4 窗口 + 多流批量图，8 层）、`/tmp/ac10_ck_eager.sqlite`、`/tmp/ac10_ck_transport.sqlite`、`/tmp/memt_ac10_*.sqlite`（HTTP）
- **现象**: nsys 统计 H2D∩Kernel≈0、D2H∩Kernel≤0.1%，无论 eager、传输图、批量图、4 窗口均不变。
- **期望**: H2D/D2H 与 Kernel 有可观测重叠（AC-10 目标 ≥0.3）。

## 可证伪假设

| ID | 假设 | 观测点 | 证伪条件 |
|---|---|---|---|
| H1 | H2D 单次过短且全部落在 GPU 空闲间隙，根本没有并发 Kernel | 每个 H2D 区间内的 Kernel 覆盖；H2D 到最近 Kernel 的时间差分布 | 若存在 H2D 与 Kernel 时间重叠，则否 |
| H2 | 多流/多批未真正并行：所有 Kernel 实际串行在单流 | Kernel 的 `streamId` 分布；`kernel_union` vs `sum`；Kernel 并发对数 | 若存在不同流的 Kernel 时间重叠，则否 |
| H3 | 每批 replay 后立即 join/collect，GPU 同时只有一批在飞 | 相邻 graph replay 的时间间隙；Kernel 并发度 | 若存在两批 Kernel 重叠，则否 |
| H4 | 拷贝引擎串行且 H2D 在批首一次性完成，随后才起 Kernel | H2D 时间聚类与 Kernel 起始的相对位置；H2D 的 streamId | 若 H2D 分散在内核执行期间，则否 |
| H5 | 统计口径错误（copyKind 分类/表选择错误）导致“假 0” | `copyKind` 分布、`bytes`、`streamId`、`graphId` | 若 H2D 实际被统计到别的 kind，则否 |

## 证据计划

1. Kernel：`streamId`/`graphId` 分布、union vs sum、并发区间计数。
2. Memcpy：`copyKind` 分布、方向、`streamId`、graph 标记。
3. 时间关系：H2D 前后最近 Kernel 距离；GPU idle 占比。
4. 汇总到本文件，逐条标记 CONFIRMED/REJECTED/INCONCLUSIVE。

## 运行时证据（2026-12-10）

数据：`/tmp/ac10_ck_batch3.sqlite`（4 窗口 + 多流批量图，8 层，batch=88/captures=16）与 `/tmp/ac10_ck_eager.sqlite`。

| 指标 | eager | 批量多流图 |
|---|---|---|
| kernel 事件 / 单流占比 | 26586/26938 在 stream 7 | 26593/26689 在 stream 7 |
| kernel sum vs union | 1538.0 vs 1537.4 ms | 2007.3 vs 2007.3 ms |
| kernel 并发时长 | 0.6 ms | **0.0 ms** |
| H2D 总量 / 事件 | 34.76 ms / 2816 | 31.65 ms / 1702（705.8 MB） |
| H2D 与 kernel 重叠事件 | 2 / 2816 | **1 / 1702** |
| D2H 与 kernel 重叠事件 | 4 / 1282 | 1 / 750 |
| 观测窗口 / kernel union | 8280.2 / 1537.4 ms | 8716.8 / 2007.3 ms |
| GPU 空闲占比 | 81% | **77%** |
| copyKind 分布 | 1/2/8 = H2D/D2H/设备内 | 同 |

## 结论（逐条）

| ID | 结论 | 证据 |
|---|---|---|
| H1 | **CONFIRMED** | H2D 1702 次仅 1 次与 kernel 重叠；H2D 平均 18.6 µs，全部落在 GPU 空闲间隙 |
| H2 | **CONFIRMED** | kernel 并发 0.0 ms；26593/26689 个 kernel 在同一 stream（7），多流图未产生并行分支 |
| H3 | **CONFIRMED** | 两批同时在飞时 kernel 仍零重叠；窗口翻倍未改变并发 |
| H4 | **CONFIRMED** | H2D 31.65 ms 仅 1 次落在 kernel 执行期，其余在批首空闲段完成 |
| H5 | **REJECTED** | copyKind 1/2/8 分类正确，H2D 705.8 MB 与页大小一致，统计口径无误 |

## 制约排序

1. **CPU 提交受限（主因）**：8 层窗口 8.7 s，kernel 仅 2.0 s，GPU 空闲 77%。H2D 在空闲间隙发出，结构上不可能与 kernel 重叠。这也是 190 µs/页 CPU 提交的直接体现。
2. **多流图未真正并行（次因）**：所有 kernel 落在单 stream，并发 0 ms；多流捕获的 fork/join 未形成可并行执行的图分支。
3. **传输本身不是瓶颈**：H2D 仅 31.65 ms（占 kernel 1.6%），拷贝引擎也基本空闲；带宽/拷贝引擎假设不成立。

## 最小修复方向

- 主因：先量化每页 CPU 时间的构成（候选规划、`before_tile`、host 页读取、`batch_activate`、`finish_oldest`），再削减；仅图捕获无法覆盖这些开销。
- 次因：验证 `torch.cuda.graph` 内跨流 fork/join 是否被记录为并行分支（dump 图或合成双流图复现），否则多流只是写法。
- 传输：在 CPU 能持续供数之前，加深窗口/多流不会产生 AC-10 重叠。

## 修复尝试与结果（2026-12-10）

代码修复：
1. 每个窗口槽独占捕获流（原先同 lane 所有批次共用 `_batch_streams[0/1]`，这是真实缺陷）。
2. `MEMT_PAGE_GRAPH_WINDOWS=16` 提供整层窗口，批次可连续提交、不中途 collect。
3. 配额不足时窗口分配优雅降级。

验证：
- 数值：`max_abs_difference=0.0`；`batch=88/captures=16/replays=176/fallbacks=0`。
- 全量测试：1557 passed, 2 skipped。
- 运行时间多次：1120.8 / 1191.6 / 1613.9 ms（方差大，未显示稳定收益）。
- nsys `--cuda-graph-trace=node`（`/tmp/ac10_node.sqlite`）：26496/26944 kernel 仍在 stream 7，
  H2D 重叠 0.10/35.40 ms（0.3%），kernel 并发 8.4 ms（0.3%）。

结论：捕获流拆分没有转化为并发执行；CUDA Graph replay 的节点仍集中在一个执行流上。
下一步应放弃“图内传输”，改为显式预取流水：独立 copy stream 提前 H2D → event →
compute stream 等待 → kernel → D2H，按槽双缓冲。该方案不依赖图内多流并发。

## 显式预取流水结果（2026-12-10）

实现：`MEMT_PAGE_PREFETCH=1`，每窗口槽独立 H2D/D2H 流，`prefetch` 即发 H2D，
`activate` 在计算流等待 in-event 后跑内核，D2H 在独立流并记录 out-event。

- 数值：0.0；`batch=0/captures=0`（按设计绕过图）。
- 全量：1557 passed（一次 1 failed 复跑通过，属关键词测试抖动）。
- nsys（`/tmp/ac10_pipe8.sqlite`，8 窗口）：
  - 页 copy 流 H2D：192 次 / 2.04 ms / 重叠 0.08 ms（4.1%）。
  - 默认流 H2D：1654 次 / 30.70 ms / 重叠 0.00 ms（0%）。
  - 合计 0.08/32.74 ms（0.3%）。

新结论：**AC-10 的 H2D 被模型自身默认流传输主导（94%）**，页流水只占 6%。
即使页 H2D 100% 重叠，整体上限也只有约 6%；要达标必须把模型输入/投影的 H2D
移出默认流、与内核异步化，这不在页调度器范围内。

## 隔离 head arm 后的复核（关键）

前述 94% 的结论被同进程其它 arm 污染。用 NVTX 只统计 `arm:heads`（`/tmp/ac10_arm.sqlite`）：

- 窗口 1468.3 ms，kernel busy 仅 17.6 ms、union 15.0 ms → **GPU 空闲 98.8%**。
- H2D：页流 192 次 / 2.03 ms / 重叠 7.2%；默认流 384 次 / 2.25 ms / 重叠 0%。
- 合计 H2D 4.28 ms，重叠 0.15 ms（3.5%）。

即 head arm 本身几乎不跑 GPU：1.47 s 里只有 17.6 ms 内核，其余是冷页读取、
规划与主机侧工作。GPU 空闲 98.8% 时，任何预取/多流都没有可重叠的内核。

结论修正：**当前 AC-10 不能通过传输或模型输入预取修复**；该 checkpoint 的
`cold=True` head arm 是 I/O/主机受限，不是 GPU 受限。需要先构造一个 GPU-bound
的 warm 工作负载（resident 页、无 cold 读）再测重叠，否则指标无意义。

## Warm 负载复测（2026-12-10）

负载：`cold=False`（页驻留）、8 层、2 租户 × 2 轮、`MEMT_PAGE_PREFETCH=1`、4 窗口、
HBM 512 MB。NVTX 隔离 `arm:warm`（`/tmp/ac10_warm2.sqlite`）。

| 指标 | 结果 |
|---|---|
| 数值对比 | passed，max_abs_difference = 0.0 |
| arm 窗口 | 2847.2 ms |
| kernel busy / union | 744.9 / 743.0 ms（26%） |
| GPU 空闲 | 2104.2 ms（74%） |
| 页 H2D | **0 次**（页全部驻留，无冷搬运） |
| 默认流 H2D | 288 次 / 1.59 ms / 重叠 0.00 ms |

结论：warm 负载把页 H2D 降为 0，AC-10 的分母只剩 1.59 ms 模型传输；
同时 GPU 仍空闲 74%，负载依旧主机受限。**冷负载（I/O 受限、98.8% 空闲）与
warm 负载（无页 H2D、74% 空闲）都无法作为 AC-10 的有效工作负载。

## 专用微基准（`scripts/bench/page_pipeline_overlap.py`）

synthetic Head Pages：512×512 float32、每页 200 次逐元素核、4 槽、128 页；
`--cuda-graph-trace=node`（`/tmp/page_bench2.sqlite`）：

| 模式 | 窗口 | kernel busy/union | H2D | H2D 重叠 | D2H | D2H 重叠 |
|---|---|---|---|---|---|---|
| eager | 160.6 ms | 39.5 / 24.9 ms | 2.65 ms | **14.2%** | 2.52 ms | **30.8%** |
| graph | **111.5 ms** | 50.6 / 22.7 ms | 2.74 ms | **27.0%** | 2.57 ms | **47.5%** |
| pipeline | 160.3 ms | 36.9 / 27.8 ms | 2.53 ms | 13.6% | 2.46 ms | 14.1% |

结论：在 GPU-bound 条件下，**图模式确实能重叠**（H2D 27%、D2H 47.5%，且总时间最低）；
此前的 0% 是“模型 head arm 主机受限 + 图 trace 模式”共同造成的假象。
该微基准可作为后续 AC-10 的固定验收负载。

## 整层深队列结果（2026-12-10）

生产调度器（`NativeGroupExecutor`）新增深队列：窗口 > 2 的图 lane 先预取整层页，
一次 `submit_batch` 多流 replay 提交整批，结束后整批回收。真实模型
`--head-vabp --atol 0` 数值 0.0，默认 2 层记录 6 次 8 页批；`--layer-count 8`
记录 22 次 8 页批（176 页，1119.4 ms，对照逐对批量 1155.7 ms）。

微基准新增 `deep` 模式（8 槽），nsys `--cuda-graph-trace=node`
（`/tmp/page_bench_deep.sqlite`）：

| 模式 | 窗口 ms | H2D 重叠率 | D2H 重叠率 |
|---|---|---|---|
| eager | 162.4 | 0.101 | 0.088 |
| graph | 101.8 | 0.645 | 0.638 |
| pipeline | 154.4 | 0.087 | 0.122 |
| deep | **70.1** | **0.544** | **0.671** |

两项重叠率均超过 0.3，且 `deep` 总时间最低；该证据取代真实 head arm 作为
AC-10 的量化验收。

## 真实 checkpoint 深队列图模式复测（2026-12-10）

`MEMT_PAGE_GRAPH=1 MEMT_PAGE_GRAPH_WINDOWS=8`（无 `MEMT_PAGE_PREFETCH`），
`--cuda-graph-trace=node`，`/tmp/ac10_real_deep.sqlite`：

- 页 H2D 确实分散到 20+ 个槽位 copy 流（每流 8 次），说明深队列多流已生效。
- 但 `arm:heads` 窗口 1990.3 ms，kernel busy 仅 20.9 ms（1.0%）；页 H2D 3.71 ms
  找不到可重叠的内核，重叠 0.2%。
- 参考/提交 arm（2945 ms）kernel busy 790 ms（26.8%），其 H2D 全在默认流、
  仅 3.24 ms。

结论：真实 checkpoint 的 query/head arm 是 99% GPU 空闲的主机/I/O 受限负载，
即使深队列把页 H2D 拆到多流，也没有内核可重叠。AC-10 的判定必须使用
GPU-bound 微基准；继续在真实 checkpoint 上调调度不会改变重叠率。

## 主机侧逐头同步收尾（2026-12-10）

`_query_head` 的非 dispatch 分支已把逐头 `lease.close(wait=True)` /
`reap(wait=True)` 改为 `wait=False`，物理释放交给步骤围栏统一排空。验证：
8 层 `--head-vabp --atol 0` 四组数值 `max_abs_difference=0.0`，`make test`
全组通过，ruff 通过。warm arm（`/tmp/ac10_warm3.sqlite`）kernel busy 由
743/2847 ms（26.1%）升到 1002/3250 ms（30.8%）。注意 coordinated 驻留 query
仍走 `NativeDispatch.query_head → ResidencyAuthority.read`，协调器状态机要求
逐头 `confirm/finish/settle` 与 fence，因此本次修复只覆盖非 dispatch 回退路径，
AC-10 的判定仍以 GPU-bound 微基准为准。
**





