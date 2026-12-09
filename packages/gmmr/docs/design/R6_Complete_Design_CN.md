# R6 完整研究设计：版本演化感知分页管理（VEPM，暂名）

状态：设计规格冻结候选；没有启用新的核心代码，没有执行验收。
GMMR 源码基线：0967c3a6659ca2e820dd14c11a4119c2b2b37699（research/r4.2-prep-a）。
MemT 源码基线：5769e8ce3354d1e941103afa919c523228dce9fa（integration/gmmr-r4-vabp）。
本文件统领 R6.1–R6.5；若与 R6.1b 初稿冲突，以本规格及配套详细设计为准。

## 1. 研究问题

动态矩阵记忆 M_t 经 Query/Update 形成 M_{t+1}，长期连续执行。有限
DevicePool B 不应决定逻辑矩阵大小；算子提供合法分解而不是让运行时猜测
数学语义。优化目标是减少从一个已发布版本到后继版本的实际搬运及更新
放大，保持与合法参考执行等价。先考虑单 Runtime、单 GPU、单用户状态、
串行事务发布、最多双槽 Tile 执行。无多用户公平、KVCache、模型权重
管理、多机或训练调度；不要求所有记忆算法都能分解。

现有 GMMR 已有 Page/Segment、不可变 PageVersion、Snapshot、
Manifest、Transaction、Host/SSD、DevicePool、Lease、Scratch 与 VABP。
现有 candidate.py / page_output_pipeline.py 在输出写回后释放设备
Allocation，transaction.py 随后构建 PageVersion 并发布；因此 GPU 输出
不能通过该路径自然成为下次更新的 GPU 副本。现有 live_pages.py 只在
有限声明顺序窗口中选择缺失字节少的候选，可能看不到上轮保留的尾部页。
现有 TaskSpec.from_adapter 仅接受 map/reduce，虽 OperatorDescriptor
声明 update 类型；现有普通 PageOutputPlan 默认完整覆盖输出，不能将
其误称为已经支持通用部分更新计划。

## 2. 设计贡献与竞争边界

VEPM 是暂名，不是已证实的新颖性结论。核心假设是将连续状态的更新
几何、不可变版本继承、输出 Allocation 所有权转移、合法后继消费顺序
联动，可以降低跨版本 H2D，避免把传统局部性优化仅应用于静态输入。

StarPU 已支持局部性调度、预取、异步重叠及一致性数据管理；DARTS
研究有限内存的任务调度和数据回收；Legion 分离逻辑区域与物理实例，
利用访问权限、依赖和 mapper 决定数据位置。不能声称这些基础思想是
首次提出。必须与强基线及相关研究比较，若没有可分辨的收益，应降低
论文主张。相关资料：
- https://starpu.gitlabpages.inria.fr/features.html
- https://www.sciencedirect.com/science/article/pii/S0167739X23000328
- https://www.sciencedirect.com/science/article/pii/S0743731525001376
- https://legion.stanford.edu/overview/index.html

三项联合机制：
A. Update-to-Page Compilation：声明式读写、几何变化、继承与新版本生成。
B. Version-Continuous Residency / COT：可回收私有输出转为已发布副本。
C. Version-Evolution Scheduling / VE-VABP：确定性后继消费提示与驻留驱动
   候选发现；无预测器、无额外 GPU pool、无越过发布屏障。

## 3. 统一数据流

Adapter UpdateSpec -> Snapshot-bound UpdatePlan -> PageTransition
(INHERIT / PRODUCE / MERGE / DROP) -> Dependency-ready Task/Tile ->
ResourceObservation -> Lease + Scratch -> Kernel -> Fence -> Stage ->
optional Retain -> Prepare -> CAS / durable publish -> Adopt or cold fallback ->
rebind actual successor inputs -> next update/query.

算法独立性来自契约和执行计划，而不是通过强制将所有矩阵操作变为
独立页更新来实现。不能合法分解的算子返回 unsupported 或走明确的
有界参考路径；不能静默改变数学依赖。

## 4. 资源和一致性

互斥物理集合：R 已发布副本（包括 active input），C 已写回候选，
A 正在计算的输出和其他非驻留资源，W Scratch，D 尚未归还的延期分配。
这些集合不重叠；sum <= B。Host、Pinned、Storage、Metadata 各有独立
预算。外部模型张量、CUDA context、Torch allocator 等不属于 DevicePool；
记录 process HBM / external envelope，不宣称整个 GPU 进程 <= B。
Host payload 有界不等于进程 RSS 或元数据恒定。页映射、版本表、调度
记录有独立空间成本。活动 Snapshot 的旧版本不可覆盖；无租约的 GPU
副本可回收，逻辑版本仍由权威后备与 Snapshot 生命周期保护。

默认 write-through：每个被更新的完整页必须已有可靠 staging 后备再发布。
COT 只省去后继实际命中的 H2D，不声称消除 D2H。GPU 权威副本与延迟
持久化不属于本设计版本。候选优化失败不影响已发布内容的正确性；
未发布失败不改变旧根；持久化 commit point 与恢复协议维持不变。

## 5. 详细设计入口

- R6.1：R6.1_COT_Protocol_CN.md（所有权、版本绑定、回收、清理、串行/双槽）
- R6.2：R6.2_Update_Compilation_CN.md（动态更新、读写与几何、通用分页）
- R6.3：R6.3_Version_Evolution_Scheduling_CN.md（后继消费、候选发现、调度）
- R6.4–R6.5：R6.4_Integration_and_Acceptance_CN.md（运行时、MemT、准入与验证）

## 6. 实施顺序与停止条件

先恢复现有 CPU 可运行基线，修复已知失败，取得日志；再实现 COT 的
独立资源契约与事务接入（默认 off），再接 UpdatePlan，最后实现
VE-VABP 与真实 MemT opt-in。每一批变更需要实测后才能启用下一批。
没有 GPU 时不得将 CPU 结果称为 CUDA 验收。当前研究分支的 push
不会触发只包含 main 的 CI；不为本次设计提交擅自修改 CI。
停止扩展 B1–B5 基础设施；只有确实阻塞核心验收的工具问题才修。

设计完成意味着接口、语义、算法、失败路径、边界和验收条件具备，
不是代码实现、实验收益或学术创新已获证明。后续发现反例时须修订设计。
