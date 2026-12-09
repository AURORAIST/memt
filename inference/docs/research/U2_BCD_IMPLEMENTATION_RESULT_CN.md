# U2-B/C/D — 统一物理账本、服务积分与执行授权联合实现

日期：2026-12-09
仓库：AURORAIST/memt，integration/v3.4-unified
基线：462405d929cebc2aaf0ef32beac87b729602df6d
代码提交：c8e47f399dab70228cef7cb15ee9a8f7ae6edd45
状态：独立严格 D0 协调层实现、CPU 专项测试通过。尚未接到真实 Native/GMMR/SGLang 执行路径，不宣称 U2 端到端验收完成。
源码：[state_coordination.py](https://github.com/AURORAIST/memt/blob/c8e47f399dab70228cef7cb15ee9a8f7ae6edd45/inference/memt_sglang/runtime/state_coordination.py)
测试：[test_state_coordination.py](https://github.com/AURORAIST/memt/blob/c8e47f399dab70228cef7cb15ee9a8f7ae6edd45/inference/tests/runtime/test_state_coordination.py)

## 1. U2-B 物理容量与逻辑角色

PhysicalLedger 使用原 TenantPool 作为唯一权益票据机制，严格路径仅接受 HBM、Host、SSD 物理预算及显式租户配额；增加 Resource.SSD，不重新实现物理 allocator。每个承诺一张票据，reserve -> preparing -> active -> retiring -> retired；不确定时 quarantine 并冻结新准入。PreparedReceipt、RetirementReceipt 绑定 claim、Owner 与 AllocationKey（pool/epoch/extent/generation）。角色变更、同租户多 holder 不增加物理计费；window 不允许转换为长期驻留角色；pinned 是 Host 子集，额外检查上限而非重复扣 Host。返回 A/R/Q、role、holder、活跃加已关闭物理 byte-ns、权益账本；未知时 capacity_known=false，Q 仅保留已承诺量，不能声称精确实际物理占用或真实超额量已完整记录。最大 claim/holder 数有界。
准备开始后只有确认无 allocation 才取消；退休请求不释放票据，确认无 holder/grant 且 receipt 匹配才释放。过期或重复退休回执拒绝且无重复扣减。当前 receipt 的 confirmed 与 actual_bytes 来自可信内部 Provider，并未在此组件直接查询 GPU event/OS/allocator；真实证据产生、真实回收和旧 age/release_session 路径替换属于 U3。Unknown 不自动解冻，需后续显式恢复或重建。

## 2. U2-C ServiceLedger

固定 CostProfile：GPU 工作单元、H2D/D2H、Host copy、SSD read/write、commit/cleanup 八维非负整数 work vector。聚合整个 grant 后每维按固定整数权重/scale 向上取整，不能以墙钟时间当作服务成本。submit 在执行前校验逐维上界及有限事件预算，返回 True 才允许首次提交；同 ID 同内容重复 submit 返回 False；confirm 可乱序、重复相同回执无额外计费；冲突/unknown 保留债务，冻结普通 grant。超界确认后停止普通工作，但保留实际成本而不截断；有界 cleanup 仍可在可信调用及原上界内记录。CostReceipt 绑定 owner、grant、profile、实际向量、积分与取消/超界状态。总账按 tenant 累加，保留未决事件，单 grant 事件表退休后释放。尚无真实模型工作量标定、共享 batch 分摊、真实硬件采样、异常超界 cleanup 恢复或持久账本。旧 matrix/ledger.py 的 telemetry 保持兼容，不作为 strict grant 的第二套收费权威；不能对同一 allocation 同时启动 legacy 和 strict 物理收费。

## 3. U2-D Deficit 与 DispatchGrant

StateCoordinator 共用短 RLock 控制物理 claim 与 grant，不在锁中运行 Provider IO。调用者提供完整且独立于 deficit 的可执行候选集合；正余额中按稳定 sequence FIFO；所有非正时批量补充至首个正余额；离开 active 清正余额保留负债。固定等权，单状态 grant，允许有界透支。选择后先实际准备 window；重新验证后 authorize，绑定 immutable Owner/Operation(snapshot/scope/work upper)、claim IDs、profile 与唯一 grant；GPU work 必须有已准备 HBM window。predebit 以 outstanding grant 反映在 effective deficit 中。start 一次性且与取消仲裁；取消后禁止普通工作，仍须 fence 并完成必要 cleanup。finish 只请求退休，待真实释放回执后 settle 实际积分并开放下一 grant。未确认或超界冻结；有限零成本/abandon 重试防止忙转。abandon 前需要补偿已准备 window。没有声称多 owner batch、任意 CUDA preemption、持久 exactly-once。
明确限制：revalidated/fenced 布尔值是可信内部调用者契约，不是独立证明。现有 Operation 是最小 ready/quote identity，并非完整 ExecutionQuote/E/W/O 跨模块实现；U3 需提供真实完整候选集、session pin、envelope、Provider reservation、work/event receipts、失败补偿，以及物理 capacity 的单一所有权。未集成现有 HTTP FairAdmission、MatrixRuntime、WorkerSessions；这些保持原行为。

## 4. 实际验收

环境 Python 3.13.5，pytest 9.0.2，隔离模块目录。沙盒不能直接 clone（GitHub DNS 不可用）。使用与 GitHub blob 完全一致的 tenancy.py 与新增实现/测试，只复用原 protocol 异常定义，没有加载完整服务。
- python -m compileall -q memt_sglang：通过。
- python -m pytest -q test_state_coordination.py test_tenancy_accounting.py：36 passed in 0.21s。
- 本次新增 18 项；U2-A 原有 18 项也重新执行，不能重复相加。
- 300 次正常授权随机成本序列：所有 settled deficit 均在 [1-U,Q]，对整个轨迹的 service difference extrema 核对任意子区间界 2(Q+U-1)。这是特定测试轨迹与条件性积分公平，不是 GPU 真实公平或延迟结果。
- 物理票据去重、角色/holder、Host pinned 子集、prepare 取消、错误/迟到 receipt、重复 allocation、byte-ns、预扣/实际结算、重复/乱序事件、start/cancel race、bounded cleanup、unknown/超界、owner/revalidation、快进 refill、债务保留、重试上限、补偿及冲突事件。
- 本地与远端 blob 核对：inference/memt_sglang/runtime/state_coordination.py = fe50908b532b9c0d5f103dc408594f9149c901ac；inference/tests/runtime/test_state_coordination.py = 0338251f58788fe259a9bf407f1f137a91ac2e84；inference/memt_sglang/runtime/tenancy.py = 1b28eea92dc2e0c4ee7540658a2777b86cf482d2。
- 未运行完整 MemT 仓库测试或真实 Native/GMMR/CUDA 服务，U1-F 真实 CUDA 仍待验收。

真实仓库复现（已部署环境）：
```bash
git fetch origin integration/v3.4-unified
git switch --detach c8e47f399dab70228cef7cb15ee9a8f7ae6edd45
cd inference
python -m pytest -q tests/runtime/test_state_coordination.py tests/runtime/test_tenancy_accounting.py tests/runtime/test_tenancy.py
```

## 5. U3 交接与退出条件

先用独立 GMMR Provider 的真实 allocation/lease/fence/retirement 与已验证 Adapter scope/work upper 接入 StateCoordinator，M2 只记录真实权益及观察、不直接分配 GPU。再接 WorkerSessions 的完整 StateSet 与 SGLang 真实合法 safe point；首个 D0 端到端两用户多轮独立数值 oracle，确认 owner/slot recycle、旧 snapshot、实际资源账本、取消与回滚、没有 legacy/strict 双计费、没有绕过授权的 Native work。保留原生 baseline。U3 未验证前不得宣称 U2 生产可用或完整系统实现。SQLite 不引入；不合并稳定 main；不增加新研究阶段。
