# 全常驻执行瓶颈诊断

## 事前问题与范围

本实验判断：在用户记忆、事务候选和原生循环状态均可常驻 GPU 时，记忆
执行还有多少可优化成本。不降低状态预算、不使用 Host 卸载、不制造 OOM
来证明容量收益。模型和单张 RTX 5090 不变，固定 seed=42。

代码基于 `integration/gmmr-r6.4-update` 的 `ad1973c`；普通 launcher 和
生产执行不变。专用测试服务才安装 `record_function` 注释和只读分配诊断接口。

## 预登记协议

- 关闭 Graph、overlap、prefix cache，先得到串行 eager 路径的可解释诊断。
  此配置的占比不能推广为默认 Graph 路径或生产性能提升。
- GPU-only MemT 状态：16 会话、2 个提交候选，Host capacity=0；不启用 GMMR
  外部驻留。原生 GDN 使用常驻池，最多 32 槽。KV token 上限 8192，原生并发
  上限 4。所有数据均可容纳于已分配的池，不作预算优劣比较。
- 实际请求串行；每格先预热 3 次，再记录 5 个未启用 profiler 的 HTTP 完整请求，
  最后单独捕获 2 个请求的 CPU/GPU trace。Profiler 数据不混入 HTTP 计时。
- 四格：短查询记忆开/关、长查询记忆开、512-token 文档提交。查询实际长度、
  实际输出 token 数必须保留，不能把不同输出长度的延迟差称为加速。
- Read-off 改变执行语义，仅用于归因。不存在“结果等价”的速度结论。
- 查询前后比较已发布张量内容 SHA256；提交前后允许状态改变。诊断开始/结束
  保存代码和记忆参数哈希、期间连续采样 GPU 任务，不停止其他任务。

## 解释和继续条件

Trace 按 CUDA launch correlation 和 CPU 外部关联 ID 将 GPU 操作归属到最内层
记忆注释；Triton kernel 缺失 External id 时仍可沿 launch correlation 关联，
无法归属的操作单列。
分别报告聚合 GPU 工作时间、时间区间并集、CPU 包含时间及实际搬运字节。
不同 stream 可以重叠，CPU 父子范围也可以嵌套，不能相加冒充端到端临界耗时。
GPU 工作占比不能直接代入 Amdahl 定律推断 HTTP 加速上限。

共享 GPU、少量样本、串行 eager 仅建立探索性诊断；不能通过正式性能门禁，
不能计算正式 p99。确认非平凡成本后才扩展真实到达轨迹和生产 Graph 路径。
若所有常驻路径下的状态管理成本都很小，应暂停将管理层作为论文主贡献。
若主要成本是投影/状态更新，则进一步研究这些计算，不能用缓存管理代替。

## 复现

在 `inference` 目录，以具备当前 SGLang 0.5.16 依赖的 Python 运行：

```bash
PYTHONPATH=. python tests/integration/resident_profile.py \
  --checkpoint /path/to/MemT-Qwen3.5-0.8B-Initial \
  --output /path/to/new-results-directory
```

共享 GPU 的探索运行必须显式添加 `--allow-shared-gpu`，默认拒绝启动。
目录包含原始 trace、分配证据、HTTP 样本、源码哈希和 GPU 采样。

## 当前结果

A33 已完成，机器可读结果见
[`benchmarks/resident_profile_summary.json`](benchmarks/resident_profile_summary.json)。
依赖为 Torch 2.11.0、SGLang 0.5.16、Transformers 5.12.1。
最终运行是 `e33-resident-bottleneck/run-5`；源码、全部 checkpoint safetensors、
tokenizer 与原生 SGLang 源码在采集前后哈希一致。四个 trace 的 GPU 操作归属率
均为 100%。最终离线分析另增加 CPU CUDA API 统计，分析器哈希和原 trace 哈希
均保留；没有改写原始观测或原采集报告。

| 观测 | 短查询，记忆开 | 长查询，记忆开 | 文档提交 |
| --- | --- | --- | --- |
| 输入 / 实际输出 token | 40 / 21 | 338 / 32 | 512 / 0 |
| 记忆模块的聚合 GPU 工作占比 | 8.17% | 8.07% | 30.69% |
| 其中状态读取 | 0.51% | 0.50% | — |
| 其中状态更新 | — | — | 20.17% |
| 其余非 compute 记忆范围的 GPU 工作占比 | 0.12% | 0.12% | 0.55% |
| 未启用 profiler 的 HTTP 中位数，5 次 | 590.03ms | 986.95ms | 70.81ms |

前三个百分比按同一格全部 GPU operation 的 duration 之和为分母，且互有包含关系，
不能相加。其中 compute.query/commit 是排除更内层状态算子、归一化等范围后的
GPU 工作归属，不把嵌套父范围重复累计。纯读取算子的工作很小，查询附加 GPU
成本主要在投影和门控。提交中的 `_fwd_h_kernel` 是较大的记忆更新计算项。
这些比例不是端到端可消除耗时，也不是 Amdahl 加速上界。

MemT 全状态池实占 **240.007MiB**，包含 16 个逻辑会话与提交/COW 预留；
测量请求实际只有一个会话。Worker Torch allocated 约 **2.54GiB**，GPU 进程
约 **3.3GiB**；Host-backed 和 external-storage 均为 false，原生 GDN 使用常驻池。
不能据此推广所有生产模型或用户规模都不需要内存管理，但本配置没有容量压力。
三个查询格的已发布张量哈希前后一致，模型权重未改变。

**CPU 管理路径也有实现开销，不能因 GPU 占比小而忽略。** 两次短查询捕获
252 次 execute 范围的 cudaStreamSynchronize、122.15ms 包含等待；两次长查询
384 次、174.87ms。与每层一次 8 个 int64 页地址上传吻合，当前
`runtime/matrix/execution.py:MatrixBatchBindings._page_table` 每次创建 GPU tensor。
这是待用独立消融确认的元数据构建/同步嫌疑，不能把包含等待全部归因于传输
64 字节，也不能直接作为优化后的节省值。提交的 state_update 范围另有 168 次
同步、30.50ms 包含时间，需进一步区分调度、元数据准备和实际等待。

短查询关闭读取的 HTTP 中位数为 445.72ms、输出也是 21 token，但读取语义不同，
不报告两者为等价加速。该格仍执行零残差注入，不能称为原生未适配模型的基线。
共享 GPU 上的全部 HTTP 数值仅作描述，不据此做显著性、p99 或正式性能判定。

下一步先用已优化的全常驻实现排除重复页表上传等框架冗余，并核对 Graph 路径；
若提交仍有显著成本，再开展状态更新计算方法的研究。尚未证明新的算法加速，
也没有修复当前 Initial checkpoint 的记忆质量问题。A33 的 8 项分析器测试、
Ruff 与差异检查通过；A33 阶段没有修改生产执行文件，后续修复见 A34。

## A34：修正常驻页表基线（事前协议）

日期：2026-12-09。在 A33 的独立全常驻条件下，对照冻结的修复前源码与候选。
模型、全部权重、依赖、显存容量、KV、实际输入和请求次序保持一致。
基线源码与 manifest 保存在本地 `e34-resident-page-tables/baseline-source`。

候选复用 PagePool 已分配的设备地址数组：当前页仍通过现有 pin 与完成事件
保活；连续地址取只读视图，非连续地址与混合/填充批在设备上拼接或清零。
不新增跨请求的长期缓存，不改状态公式，不取消事务/代际/租约检查。
单样本连续布局零新地址表分配；批量或不规则布局仅分配结果大小的设备元数据。
CPU 地址表、Host TILED、GMMR 外部后端的语义保持原有边界。

门槛：修复前后每格所有查询 token、每个已发布张量哈希完全相同；查询不修改
已发布状态；发布/回滚/混合用户填充/页复用/延迟完成测试通过。相同输入的
execute 范围地址 H2D 和对应同步应消失，状态池预算不增加。HTTP 时间在
profiler 之外测量；共享 GPU 下只报告探索值，不宣称显著加速，不混用 read-off。
先修复这项框架冗余，再判断状态更新计算是否构成研究问题。

### A34 验收结果

冻结基线与候选均完整运行；全部查询 token（含 profiler 捕获请求）与每格开始/
结束的六层 Published 张量哈希逐位相同。每臂实际运行 30 次查询和 11 次写入
（含预热、捕获及初始化），其中未启用 profiler 的 HTTP 样本每格 5 次。
原生 SGLang、checkpoint 全部 safetensors 和 token 配置哈希一致，两个源副本
各自在采集前后未变。测量候选与当前工作区运行代码一致。

| 项目 | 冻结基线 | 修复后 |
| --- | --- | --- |
| 两次短查询 execute 范围地址 H2D / 同步次数 | 252 / 252 | 0 / 0 |
| 两次长查询 execute 范围地址 H2D / 同步次数 | 384 / 384 | 0 / 0 |
| 两次提交 execute 范围地址 H2D / 同步次数 | 24 / 24 | 0 / 0 |
| 状态池 | 251,665,920 字节 | 251,665,920 字节 |
| 短查询 HTTP 中位数 | 574.54ms | 514.24ms |
| 长查询 HTTP 中位数 | 955.80ms | 845.42ms |
| 提交 HTTP 中位数 | 79.64ms | 79.53ms |

状态池、Torch allocated、reserved 和每格临时分配峰值均相同；原值保存在机器
可读结果中，没有宣称总进程显存减少。这里消除的是页表构建路径的 H2D/同步，
其他路径的同步仍存在，不能称为全服务零同步。

查询探索性中位数下降 10.49% / 11.55%，提交下降 0.14%、可视作基本不变。
未受该修复影响的 read-off 控制格也下降 2.80%，提示共享 GPU/顺序运行的
计时噪声；本轮只有一个 baseline→candidate block，不报告显著性或正式加速。
不将两个不同读取语义的格互相计算加速。

当前集成分支完整回归 **437 项、125 子测试通过，零跳过**；进一步加强物理
槽位复用及 generation 变化后的检查，13 项地址表测试通过。覆盖连续/不规则/
重复/倒序/跨几何地址、混合样本与 padding、发布/回滚、旧快照及延迟完成。
CPU 行为和 Host TILED 路径仍通过已有回归。

全回归同时发现并修正了此前 GMMR 测试滞后于公开 SPI 的断言：
`stage_update` 返回 PipelineAdmission，其字段为 tile_count/depth；不再假设
旧 LivePageReport。仍验证实际 Head 执行顺序、输出、候选分配身份和回滚。
非法配置测试改为检查未附着 backend、未占用槽位，移除不存在的 pool.close。
初始失败已在冻结旧源码复现，原日志保留，没有跳过这些测试。

GMMR 用 git archive 从既有对象库固定到统一交付 revision
`fa4101d8c294612961d3e0fab36cdd8f18b3cfa7`，仅在独立目录通过 PYTHONPATH 提供
给全回归。没有改动其他聊天使用的 GMMR checkout 或替换已安装依赖。
全常驻 HTTP 对照不启用 GMMR 外部驻留。

复验全回归时，将该 revision 的 GMMR 包根目录显式放入 PYTHONPATH，避免
误用系统环境中旧的 editable checkout：

```bash
PYTHONPATH=.:/path/to/frozen-gmmr-fa4101d \
  MEMT_TEST_REQUIRE_CUDA=1 MEMT_NO_AUTOTUNE=1 \
  python -m pytest tests --ignore=tests/integration -q
```

结果摘要：[`benchmarks/resident_page_tables_summary.json`](benchmarks/resident_page_tables_summary.json)。
完整源码副本、依赖 manifest、原 trace、样本、XML 与比较报告位于本地
`evidence/e34-resident-page-tables/`。

后续应在 Graph 路径和实际读写混合负载上确认瓶颈，再研究状态更新计算。
这次属于基线修正，不作为新的记忆算法贡献，也没有改变冻结模型或解决召回质量。

## A35：Graph 与脚本读写混合负载（事前协议）

2026-12-09。使用 A34 修正后的常驻实现，对照 eager 和 prefill+decode
breakable Graph；相同模型、seed=42、KV/状态/工作区配置、请求序列和四个逻辑
会话。逻辑会话不是已认证多租户，测客户端并发 1 和 4，不模拟真实到达率。
负载为脚本化多轮协议调用，不冒充已采集的生产流量或有用的记忆质量评测。

每格 20 个操作，写入占比 10% / 50% / 75%。每次写入 512 token，提问最多
32 个输出 token，实际输入/输出长度保留。 correctness、未启用 profiler 的
两轮计时、单独捕获一组读写 block 三个阶段各自重置、按相同文本初始化四会话。
正确性阶段串行核对每次状态；计时/捕获阶段按并发分 wave，保持每用户顺序，
同时写入不超过原有两个准入许可，记录服务端实际 batch 大小而非把排队算并发。
短提示实际为 26 token；prefill 档位采用 32/64/128/256/512，decode 为 1/4，
避免最小档位 64 超出短提示两倍而触发原生 padding 回退。
初版 wave 负载保留为调度对照：各用户独立的操作会被全局屏障一起等待，不能
代表独立用户。并发 4 的最终主结果改用四个独立顺序流，客户端仅限制同时
提交不超过两个许可，不在不同用户之间设置屏障。两种策略不得交叉计算加速。
正确性阶段逐操作保存输出和 Published 指纹；导出/哈希不进入计时或 profiler。

Graph 仅允许只读查询重放，提交仍按原有 eager 事务语义执行。必须在底层
backend.replay 成功返回后记录实际次数；采集期间还须观察 cudaGraphLaunch，
只报告 capture/admission 或启动开关不能通过。写入期间不能出现 Graph 重放。
Graph 额外分配单列，不能声称总显存与 eager 相同；状态/KV 预算不变。

两臂逐操作 token/发布状态必须相同，查询不能改写状态；报告实际墙钟吞吐、
读写各自延迟和混合 GPU 工作占比。GPU operation duration 不是端到端临界时间。
Graph kernel 若缺少关联 ID，明确报告归属缺口，不能把缺口算作记忆优化收益。
共享 GPU 和少量脚本样本只能用于瓶颈归因，不通过正式显著性或生产性能门禁。

### A35 结果与研究判断

本轮完成 eager/Graph × 串行/并发 4 的协议对照，另保留两臂 wave 屏障控制。
共六次完整运行、1,752 次受管理模型操作（含初始化和预热），没有替换模型、
tokenizer 或硬件。三组配对的所有正确性/计时/捕获查询 token、每个发布状态的
六层张量哈希，以及计时结束时四个会话的状态均相同。查询不改写状态，写入
没有进入 Graph 重放。共享 GPU 的计时不用于通过正式性能门禁。

**Graph 范围需要准确区分：本轮把骨干的 prefill/decode 放入 Breakable Graph，
MemT 记忆 hook 的计算仍是 eager。** 已存在的独立 MEMORY_DECODE_GRAPH 路径
没有启用，因此不能称为已经验证所有 Graph 配置或最优常驻实现。实际重放在
native backend.replay 成功后计数，且每个 Graph profiler block 观察到原生
cudaGraphLaunch；没有用 capture/admission 代替重放证据。

独立用户流的三个比例在 eager 与 Graph 两臂都实际形成过 native batch 4。
相反，初版 wave 控制的 balanced 负载只有 batch 1。此差异来自客户端屏障，
不能误报为服务端并发上限。主结果采用独立流，wave 数据单列保留。

以下是状态更新算子占聚合 GPU operation duration 的比例，不是端到端临界
时间，不可代入 Amdahl 定律，也不是模型记忆质量指标：

| 写请求占比 | 串行 eager | 串行 Graph | 四个独立用户流 eager | 四个独立用户流 Graph |
| --- | --- | --- | --- | --- |
| 10% | 0.108% | 0.068% | 0.294% | 0.195% |
| 50% | 0.939% | 0.661% | 0.910% | 0.615% |
| 75% | 2.570% | 2.285% | 1.816% | 1.222% |

这些脚本的每次写入为 512 token、提问为 26 token、生成预算为 32 token。
提问是计数任务，不依赖记忆内容；到预算停止是有意的计时设置，不能作为完整
记忆任务或召回成功。不同真实任务的输出长度、到达率和读写依赖可能不同，
因此不能据此断言所有生产场景的记忆管理都没有价值。

Graph 在本次样本中的墙钟吞吐普遍更高，但这来自已有的原生执行模式，不能
记作新的管理算法贡献。共享 GPU 的重复波动很大，例如并发 4 读多负载的
eager 为 3.78/2.61 请求每秒、Graph 为 3.88/5.90；这不支持精确倍数或显著性
主张。完整的每轮墙钟、输出数、native batch 分布和 GPU 工作占比均在机器
可读报告中，未只选最好一轮。

状态池始终为 251,665,920 字节、KV 上限 8192、原生请求上限 4，全部常驻。
四用户主实验 eager 的 Torch allocated 约 2.540GiB，Graph 约 2.571GiB；
Graph 的额外分配已单列，没有宣称同总显存。固定配置没有显存容量压力。
六次运行各自的源码/权重哈希前后不变，跨臂生产运行代码、原生 SGLang 与
checkpoint 哈希相同。最初 eager 串行副本与最终配置 helper 仅差新增 32-token
Graph 档位，已独立验证两份 helper 生成的 eager argv 和环境完全相同。

新增 10 项混合负载门禁测试，覆盖缺失操作、查询改写、写入误重放、token/
最终状态不一致、伪 Graph 证据、客户端策略混用和用户顺序保持。
固定 GMMR 依赖后完整回归 **447 项、125 子测试通过，零跳过**，Ruff 与差异
检查通过。模型记忆参数仍未训练，已有 Initial checkpoint 召回 0/8 的缺口未变。

摘要：[`benchmarks/graph_mixed_summary.json`](benchmarks/graph_mixed_summary.json)。
本地原始来源：`evidence/e35-graph-mixed/`，包括三个冻结源码版本、启动等价
检查、预热/请求序列、源哈希、GPU 采样、trace、全部状态哈希与 XML。

当前证据不足以把“容量扩展”或“状态更新 GPU 加速”作为这一固定配置的主要
研究贡献。下一步先验收代码中已有的 MEMORY_DECODE_GRAPH，补齐优化基线；
之后应围绕有效记忆任务与实际瓶颈重新确定研究问题，而非预设管理层必须有大收益。

复现某一主实验，例如四个独立用户流的 Graph：

```bash
PYTHONPATH=. python tests/integration/mixed_resident_profile.py \
  --checkpoint /path/to/MemT-Qwen3.5-0.8B-Initial \
  --native-mode graphs --concurrency 4 --execution-strategy independent \
  --output /path/to/new-output-directory
```

## A36：已有 MemoryDecodeGraph 验收（协议与结果）

2026-12-09。比较 A35 的骨干 prefill/decode Graph 与已有 MEMORY_DECODE_GRAPH
组合配置，模型、权重、硬件、状态/KV 预算和请求序列固定。本轮不新增记忆算法。
组合配置同时启用其必需的 SLOT_READ/PADDED_DECODE_QUERY，故不能把配置间
时延差全部归因于单一 Graph 开关。对照保持 A34 修正的常驻页表路径。

先做短/长查询、关闭读取、写入的独立烟测，再做四用户独立流、写入占比
10%/50%/75% 的混合对照。必须观察六层都被捕获、真实 backend decode 重放与
MemoryDecodeGraph 准备计数对应，decode 不再执行 eager 的六层 run_layer。
写入仍 eager，所有 token 与 Published 状态按 A35 的门禁精确比较。

额外图工作区与 pinned 元数据缓冲分别记录。捕获后的记忆 kernel 可能归到
cudaGraphLaunch，不能把 profiler 的 memory scope 减少当作 GPU 计算消失。
共享 GPU 仍只做探索性计时，不宣称质量提升或正式性能显著性。

验收期间修复了已有实现的元数据生命周期问题：原来在 DMA 尚未完成时会
继续分配 pinned 源缓冲，现在固定最多两块、捕获后布局不变；全部忙碌时先等
最早可复用的源完成。开始上传前失效旧签名，部分拷贝失败后必须重新上传完整
页表；即使部分失败也记录完成事件，事件无法记录时拒绝后续上传，防止误用
仍在被 DMA 读取的主机内存。延迟事件、拷贝失败、事件失败均有故障注入测试。

两臂从同一冻结源码分别启动，完整执行 **584 次受管理操作**，其中工作负载
392 次，另有初始化写入与预热查询 192 次。三种读写比例都实际形成过 native
batch 4。正确性序列、无 profiler 的计时序列和 profiler 序列输出 token 全部
一致；逐操作六层 Published 状态及并发后四用户最终状态全部一致，查询未改写
状态、写入未进入 Graph。六层 `[3, 7, 11, 15, 19, 23]` 均捕获到 `[1, 4]` 档位。

记忆 Graph 臂最终实际 decode 重放 **3376 次**，与准备计数完全相同，解码 eager
记忆层调用 **0 次**；门禁还逐一核对每个正确性查询、每轮计时和每个 profile
block，未只依靠最终累计数。实际使用一块 1568 字节的 pinned 元数据有效载荷，
上限两块共 3136 字节；这不是 pinned allocator 保留内存总量。该轮未触发回压，
两块同时未完成时的等待行为由故障注入覆盖。

下面完整列出各两轮的端到端吞吐，单位请求/秒，包括读写请求。两臂顺序运行，
共享 GPU 上还有其他作业，不能据此判定稳定加速或稳定退化：

| 写请求占比 | 骨干 Graph 两轮 | 记忆 Graph 组合配置两轮 |
| --- | --- | --- |
| 10% | 7.139 / 6.455 | 4.607 / 4.707 |
| 50% | 6.553 / 7.815 | 8.198 / 8.450 |
| 75% | 10.161 / 10.317 | 10.463 / 8.677 |

状态池仍为 251,665,920 字节，KV 上限 8192、请求上限 4、Host 状态容量 0。
记忆 Graph 臂在三格 profile 后的 Torch allocated 均比对照多 6656 字节，
reserved 相同；短时 peak allocated 的差异也保留在 JSON，不能只用稳定态数值
代表峰值。权重和原生 SGLang 源码前后、跨臂哈希均相同，冻结 Python/patch
源码与当前工作区一致。模型未训练，本轮未重新评测先前 Initial 召回 0/8 的问题。

新增 8 项元数据生命周期测试和 7 项记忆捕获证据门禁测试；固定 GMMR 依赖
`fa4101d8c294612961d3e0fab36cdd8f18b3cfa7` 后完整回归 **462 项、125 子测试
通过，零跳过**，Ruff 与差异检查通过。摘要：
[`benchmarks/memory_decode_graph_summary.json`](benchmarks/memory_decode_graph_summary.json)。
本地原始来源：`evidence/e36-memory-graph/`，包含冻结源码、双臂启动参数、
输入、全部状态哈希、trace、GPU 采样、`comparison.json` 与完整回归 XML。

已有记忆捕获功能的正确性与有界元数据验收完成，但性能收益尚未通过验收。
下一步先用交错顺序对照及 CPU/调度分析定位读多负载的吞吐差异，再决定是否
值得设计新优化。现有 Graph 功能应作为强基线，不能算作新记忆算法贡献。

复现对照时，分别在新输出目录运行下面的命令，候选臂将 `graphs` 改为
`memory_graph`。固定同一源码、checkpoint 和 GPU 条件；共享 GPU 时显式添加
`--allow-shared-gpu`，这只允许探索性计时：

```bash
PYTHONPATH=. python tests/integration/mixed_resident_profile.py \
  --checkpoint /path/to/MemT-Qwen3.5-0.8B-Initial \
  --native-mode graphs --concurrency 4 --execution-strategy independent \
  --output /path/to/new-output-directory
```

## A37：读多负载交错对照（协议与结果）

2026-12-09。针对 A36 中读多负载的差异，固定同一源码、模型权重和 RTX 5090，
按 A–B–B–A 顺序独立启动四次服务：A 为骨干 Graph，B 为记忆 Graph 组合配置。
仅运行预先声明的 `read_mostly`，四用户独立流、每次 20 请求、写入占比 10%，
每臂每次启动计时四轮。初始化、预热、状态导出和 profiler 均在计时外。

测试入口改为仅在 profiler 开启时创建 record_function 标记，避免未捕获路径
在普通计时中额外支付逐层标记成本。A36 保留历史原始数据，不能直接跨版本
计算加速。记录管理 begin/finish、Graph 元数据准备和原生重放的主机调用墙钟；
这些量可能包含等待且父子范围重叠，不能相加当 CPU 忙碌时间或端到端临界路径。
profiler 分开记录元数据上传、事件缓冲、所有权验证及原生重放，不把捕获后的
kernel 错算成消失的记忆计算。仍检查逐操作状态、输出、实际重放和 batch 分布。

共享 GPU 上其他作业保持运行，采样进程和 GPU 利用率。交错顺序只能降低单向
时间漂移的影响，不能消除共租户干扰，也不构成独占 GPU 的正式性能验收。

四次启动已完成，**632 次受管理操作**，含 440 次工作负载操作与 192 次初始化/
预热操作；其中普通计时 320 次。每次都实际形成 batch 4，四组交叉比较的输出
token、逐操作六层状态以及并发后四用户最终状态全部一致，查询未修改状态，
写入未重放 Graph。各次源码/权重前后未变，跨臂运行代码、原生 SGLang 与权重
哈希相同。两种配置均保持 251,665,920 字节状态池和既定 KV/并发预算。

下表保留全部计时，单位请求/秒；“合并吞吐”为总请求数除以总墙钟，未选最好轮：

| 顺序 | 配置 | 四次普通计时 | 本次启动合并吞吐 |
| --- | --- | --- | --- |
| A1 | 骨干 Graph | 7.286 / 6.412 / 7.245 / 7.187 | 7.013 |
| B2 | 记忆 Graph 组合配置 | 6.926 / 6.861 / 6.901 / 6.964 | 6.913 |
| B3 | 记忆 Graph 组合配置 | 4.599 / 5.882 / 5.077 / 6.859 | 5.478 |
| A4 | 骨干 Graph | 7.224 / 6.414 / 7.236 / 7.204 | 7.001 |

记忆 Graph **尚未证明端到端优势**，同一配置在 B2/B3 之间也有较大变化。
共租户进程保持运行，各次 GPU 利用率采样跨度约 0–95%；这不足以归因具体
计时差异。当前不能确定差异来自共租户干扰、驱动调度还是组合路径的交互。

执行路径方面，四个 profile 块分别实际执行 99 次 decode 重放。只统计
`native.decode_replay` 内的 cudaGraphLaunch，骨干 Graph 每步 **13 次**，
记忆 Graph 每步 **1 次**。prefill 的 launch 必须另计；将整个 profile 的 launch
总数除以 decode 次数会混入 prefill，不能当作每步 decode 的 launch 数。
捕获后 eager 记忆层调用保持 0，实际记忆重放与准备数一致。

普通计时中的主机调用墙钟显示：骨干 decode backend 平均约 6.62–6.66ms/
次，捕获后约 0.022–0.025ms/次，但候选每步仍有 **1.43–1.59ms** 的元数据准备。
调用墙钟包含等待，异步提交后的等待也可能落在后续步骤；这些局部时间差
不能直接视为端到端收益。四个 profile 块的聚合 GPU operation duration 仍在
1.188–1.227 秒之间，捕获后的记忆计算并未因 Python scope 消失而消失。

为定位元数据内部的重复工作，另在独立副本中做了一次 CPU 调用剖析，额外
74 次受管理操作，**其计时未纳入 ABBA**。只在 profiler 开启且进入 metadata
upload 时启用 cProfile，时钟为 `time.thread_time`，不将线程阻塞墙钟直接当 CPU
时间。该工具显著扰动调用耗时，因此这里只用调用结构与计数判断优化候选：

| 99 个 decode 步中的调用 | 次数 |
| --- | --- |
| `MatrixBindings._addresses` | 1674 |
| `PageTable.get` | 13392 |
| `ledger.record_reservation` | 13392 |

调用树集中在重复的不可变页表查找、pin 和预留记账。下一项候选是**以不可变
快照/版本为边界复用地址解析，并减少重复绑定工作**；每次使用仍须验证租约、
generation 和版本，页引用保持到 GPU 完成，写入或槽位复用必须失效。此处尚未
实现该候选，也未承诺它会转化为稳定的端到端收益。

本轮产品运行代码未新增优化；改进集中在测量入口、按阶段成本记录和缺失负载
门禁。新增 3 项回归，完整 **465 项、125 子测试通过，零跳过**，Ruff 与差异检查
通过。模型权重未变，本轮不验证或声称记忆质量提升。

摘要：[`benchmarks/graph_abba_summary.json`](benchmarks/graph_abba_summary.json)。
原始来源：`evidence/e37-graph-abba/`，包括事前协议、四次冻结源码运行、全部
计时/状态/trace/GPU 采样、独立 CPU 剖析副本及其精确补丁、源码哈希与回归 XML。

复现时依次用 `graphs memory_graph memory_graph graphs` 启动下面的命令，每次
指定新的输出目录，保持同一源码与 checkpoint。共享 GPU 时显式加
`--allow-shared-gpu`，并将结果保留为探索性证据：

```bash
PYTHONPATH=. python tests/integration/mixed_resident_profile.py \
  --checkpoint /path/to/MemT-Qwen3.5-0.8B-Initial \
  --native-mode graphs --concurrency 4 --execution-strategy independent \
  --workloads read_mostly --repeats 4 --output /path/to/new-output-directory
```

共享 GPU 需要显式 `--allow-shared-gpu`；复现 wave 控制时改用
`--execution-strategy waves`，两种策略的数据不得交叉计算加速。

## A38：有界快照地址解析复用（协议、实现与结果）

2026-12-09。在通用 MatrixBindings 上复用不可变 PageTable 的有序 TileKey 元组
解析结果。只缓存 PageRef，绝不缓存裸地址、租约或 pin；每次消费仍重新 pin，
保持原有 reservation/版本/代际检查和 GPU 完成保护。可变候选映射、列表、
自定义键及超限请求走原解析路径。以 tuple 身份匹配，避免 bool/int 等值键
绕过路由合法性校验。发布新根自然隔离，回滚保留旧根，弱引用不延长根寿命。

每个 SegmentManager 最多 128 组、4096 个引用，估算保留字节上限 256KiB，
三者同时约束；计数包含借用键/引用的保守大小和容器预留，不等同于 allocator
RSS。旧根销毁的条目在 miss 或 metrics 时移除。固定 Host 元数据 allowance
已包含该固定缓存，HBM、状态容量和 KV 预算不变。

冻结改动前后的源码，保持两臂测试入口相同；都开启同一 MemoryDecodeGraph
组合配置，唯一产品差异为上述通用解析缓存。按 baseline/candidate/candidate/
baseline 四次独立启动；四用户独立流，读写比例 10%/50%/75%，每格普通计时
两轮。检查所有输出、逐操作状态与并发最终状态、实际 Graph 重放、元数据
缓冲及解析缓存界限。共享 GPU 只做探索性性能比较，不承诺显著收益。

实现位于通用 `runtime/matrix/resolution.py`，由 SegmentManager 持有；
MatrixBindings 读不可变表时使用，写入候选映射仍逐次解析。没有模型/层号/
矩阵尺寸特判，也没有新增 SGLang 原生源码补丁或实验开关。缓存只接收冻结的
TileKey 和 PageRef；自定义键及任意 tensor payload 不缓存。tuple 身份使相同
值但不同合法性的键不能借命中绕过验证；弱引用与容量淘汰均有回归覆盖。

四次启动完成 **1168 次受管理操作**，其中普通计时 480 次。三种负载均实际
形成 batch 4，四个跨臂组合的输出 token、逐操作六层状态和并发后四用户最终
状态全部相同。查询未修改状态、写入未进入 Graph，六层记忆捕获和真实重放
仍正常。模型、checkpoint、原生 SGLang 和测试入口相同，源码前后哈希未变。

以下保留全部普通计时，单位请求/秒：

| 顺序 | 配置 | 10% 写入 | 50% 写入 | 75% 写入 |
| --- | --- | --- | --- | --- |
| A1 | 原有记忆 Graph | 6.713 / 6.713 | 5.873 / 8.249 | 7.342 / 8.387 |
| B2 | 加入解析复用 | 7.043 / 7.294 | 7.753 / 9.072 | 10.022 / 8.659 |
| B3 | 加入解析复用 | 6.942 / 6.933 | 7.801 / 6.460 | 10.626 / 8.947 |
| A4 | 原有记忆 Graph | 6.782 / 6.692 | 6.209 / 8.205 | 10.080 / 6.550 |

每种配置、每种负载共 80 个计时请求，合并吞吐为总请求数除以总墙钟。
元数据列为普通计时阶段调用计数加权的每次主机调用墙钟，包含等待：

| 写入占比 | 基线→候选吞吐（请求/秒） | 本轮观测变化 | 元数据准备基线→候选（ms/步） | 调用墙钟下降 |
| --- | --- | --- | --- | --- |
| 10% | 6.725→7.050 | +4.8% | 1.518→0.855 | 43.7% |
| 50% | 6.963→7.660 | +10.0% | 1.460→0.773 | 47.1% |
| 75% | 7.884→9.498 | +20.5% | 1.175→0.582 | 50.5% |

这是共享 GPU、单 seed、每次两轮的探索结果，**不能宣称正式显著性或所有场景
全面优于基线**。缓存更适合稳定的不可变 tuple 工作集；冷启动、版本频繁变化
或超过容量时收益可能降低，仍需专门评测。状态池仍为 251,665,920 字节，
Host 状态容量 0、KV 上限 8192、原生并发 4。缓存仅增加有界 CPU 元数据，
profile 采样的估算保留量最大 117,312 字节，硬上限 262,144 字节；未将采样
最大值声称为 allocator RSS 峰值。完整 Torch allocated/reserved/peak 数值保留
在 JSON；同一负载四次运行的这三项采样数值均相同，没有用状态池不变代替
总显存检查。

另做独立 CPU 剖析，额外 74 次受管理操作，其计时不计入上述吞吐。与 A37
匹配的旧实现剖析对比，生产代码/原生 SGLang/权重哈希已核对。相同的 99 个
解码步中，调用数为：

| 元数据内部调用 | 基线→候选 |
| --- | --- |
| `PageTable.get` | **13392→0** |
| `PageManager._pin` | **1674→1674** |
| `ledger.record_reservation` | **13392→13392** |

这验证了解析工作被复用，pin 与预留记账均保留；不是通过省掉生命周期检查
获得局部收益。该剖析使用 `time.thread_time` 且与 native profiler 同开，会明显
扰动 CPU 时间，因此只用调用结构和计数说明机制，不拿它估算 HTTP 延迟。

新增 **15 项**测试：不可变根更新与缺页、候选可变映射绕过、等值非法键、
自定义键、弱根 GC、三种容量界限、超限回退、并发命中、每次新 pin/记账、
释放后物理槽复用、旧快照/发布/回滚隔离、未完成事件保护、任意 tensor payload
不被缓存，以及真实 CUDA gather 的不同用户非零值和零填充。后者直接验证
缓存命中的地址读取，避免仅靠当前未训练模型的输出一致性判断正确性。
完整回归 **480 项、125 子测试通过，零跳过**，Ruff 与差异检查通过。测试固定
GMMR 依赖版本沿用 A37。模型权重未变，本轮不声称记忆质量提升。

摘要：[`benchmarks/snapshot_resolution_summary.json`](benchmarks/snapshot_resolution_summary.json)。
原始来源：`evidence/e38-snapshot-resolution/`，包括两份冻结源码和哈希、
事前协议、四次全部请求/状态/trace/GPU 采样、独立 CPU 剖析与补丁、最终测试
源码及完整 XML。基线与候选测试入口字节相同，产品差异仅在矩阵解析复用及
其初始化；最终工作区测试的一处 import 空行调整已按 AST 验证等价，追加的
CUDA 数值测试另行归档，执行中的冻结源码未改写。

复现时分别在改动前/后的冻结源码目录使用同一命令与新输出目录，顺序为
baseline/candidate/candidate/baseline。固定同一 checkpoint；共享 GPU 时显式加
`--allow-shared-gpu`：

```bash
PYTHONPATH=. python tests/integration/mixed_resident_profile.py \
  --checkpoint /path/to/MemT-Qwen3.5-0.8B-Initial \
  --native-mode memory_graph --concurrency 4 --execution-strategy independent \
  --repeats 2 --output /path/to/new-output-directory
```

## A39：版本感知的原生 resident radix（事前协议）

2026-12-09。复用 main 的内容身份与前缀命名空间实现，选择性移入当前集成分支，
保留 GMMR、MemoryDecodeGraph 与 A38 解析缓存。当前安装的 SGLang 原生常驻
Mamba/GDN 池可直接由 MambaRadixCache 保存/恢复循环状态；本轮不引入另一条
GDN offload/provider 或 HiCache L2 路径，也不改共享原生依赖源码。

新增显式 `--enable-memory-prefix-cache` 入口，默认关闭。先限定 Qwen3.5 适配、
单卡单 rank、串行 full prefill、page size 1、no_buffer、有限 Mamba 槽数；暂不与
streaming session、Host MemT 状态或 TILED 状态窗口组合。启动时拒绝未支持组合。
查询键由服务端确认的发布内容身份、read mask、engine/rank 和 owner 组成；
未配置租户的会话按 incarnation 隔离，受信任的静态租户映射才允许同 owner
跨会话共享。客户端不能指定 MemT extra_key；普通请求也不能占用保留前缀。

固定现有 Initial checkpoint、权重、seed42、RTX5090、状态/KV/并发预算。
比较 radix 关闭的 eager、radix 开启的 eager、radix 开启的 memory_graph。
先烟测实际 cached_tokens，再验收重复前缀命中、相同内容的不同 owner 隔离、
private write/import、abort 保持旧版本命中、publish/import/reset/read mask 隔离、
另一 owner 不因本 owner 更新而失效，以及超过 32 个 GDN 槽后的逐出重算。
所有查询输出和发布状态与关闭 radix 的对应请求比较，Graph 观察实际重放，
不把 capture/admission 当作执行。共享 GPU 不作正式吞吐显著性结论。

烟测补充：当前依赖实际选择 UnifiedRadixCache（支持 Mamba checkpoint），
已经观察到 127-token 前缀命中和克隆到另一默认会话后的零命中。最初脚本仅
允许旧类名 MambaRadixCache，因类名断言而停止；没有观察到查询/状态错误。
验收改为记录实际内置 backend 并验证 supports_mamba，拒绝自定义 backend。
另增加 read mask=false 的无内容依赖规则：记忆不参与前向时，命名空间保留
owner/epoch，但不随记忆内容版本变化；随后重新开启读取必须使用新内容身份。

数值检查点补充协议：第一次完整对照发现，no_buffer 的任意位置检查点使并发
请求的第 32 个 greedy token 与关闭缓存不同，候选分数存在并列。FP32 LM head
诊断仍未消除开关缓存后的差异，故不采用该精度变化，也不缩短输出规避问题。
原生 extra_buffer 的分块检查点原型保持原有 BF16，并通过三臂 204 次查询的
逐 token/状态交叉比较。最终支持路径改为 Triton GDN + extra_buffer，检查点
必须对齐原生 GDN chunk。为避免把 decode 递推产生的检查点与 full-prefill 的
计算路径混用，decode tracking interval 必须为 chunk 的倍数且大于显式 context
上限；本例 context=2048、interval=4096、chunk=64，仍固定 32 个物理 GDN 槽。
缓存可复用长度按原生检查点粒度验收，不要求复用整个 127-token 前缀。
