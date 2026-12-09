# U1-B/C/D 联合实现与验证记录

日期：2026-12-09
实现仓库：AURORAIST/gmmr
分支：integration/u1-payload-reservation
基线：a432aadfa3354c33c11fdb4860c205c93a5aa187（U1-A）
实现提交：225aafe5bc44bb120f4c8ff99a742b7c03e8f672
CUDA 验收用例提交：0a0820784d2e521c869d87197ffb26b2deded898
状态：固定布局、每页一次写入、D0 单槽保护模式的联合实现已通过 CPU 专项测试；CUDA 未实际通过验收。未合并稳定分支。

## 1. U1-B：事务级 payload 生命周期

- Transaction.reserve_update_pages(coordinates) 在写入前声明固定几何的唯一 Page 坐标，按有效边缘页形状计算精确 payload 字节。
- PackedStagingStore.reserve_payload 在新 pack 上取得 U1-A token；每次 put 使用同一 token。
- 成功写入 R->A，commit 验证完整 coverage，使用现有 COW/CAS、pack adoption 和 seal/close；rollback 使用既有私有候选清理路径。
- 拒绝重复坐标、越界、错 shape/dtype、未完整覆盖的 commit，以及保留模式下的 resize/relayout。旧版本/冲突仍由原事务系统验证。
- Runtime 的普通存储检查同时考虑其他事务的未消费 reservation。
- 此为受管 payload 预算，不等同 OS/SSD 真实空间预分配。

## 2. U1-C：元数据额度

继续使用 Runtime._metadata_lock 和既有 _planning_metadata_entries 预算计数。n=base Page 数、k=声明变更 Page 数：
- publish bound = min(n, k*bit_length(n)) + k + 2；
- declaration/staging identities = 3k+1；
- managed protected update 预留最大 Tile 的 reads + 2*input_pages + fragments 条目；
- commit 在 metadata lock 内释放 publication credits，随后生成实际注册的 PageVersion、PageMap、SegmentVersion、Manifest；staging 与 planner credits 持有至安全 close；
- payload reserve 失败补偿 metadata；竞争拒绝、CAS 冲突及 rollback 归还；Runtime.close 阻止未归还 metadata reservation。
这是逻辑条目计数，不是 Python heap byte 上界、持久 journal/数据库容量保证。

## 3. U1-D：保护执行窗口 W

入口：Runtime.execute_update(..., options=UpdateExecutionOptions(protected_window=True))。
只允许 FIFO、pipeline_depth=1、无 named scratch、固定完整 Page writes；旧路径保留原行为。预先验证全部 tile，取得一个现有 DevicePool 的真实连续 allocation，包含对齐后的 input、output、workspace。其大小采用最大 tile.minimum_pool_bytes，基址采用所需最大 dtype/pool alignment。
逐页使用冻结 Snapshot 的 CPU PageLease 验证版本，blocking H2D，借用 DeviceLease typed views，在指定 stream 执行 kernel，fence 后 blocking D2H，写回原 PackedStagingStore。同一 W allocation 循环复用；W 不进入 COT 或 residency。失败时必须确认 fence 后才释放；不确定 transfer 保留 cleanup owner 并走保守同步恢复。
首版 W 保护的是一次 managed update 的实际设备工作区；并非长期跨事务的系统保留 lane。Host scratch 仍是检查而非真实预留；没有双槽/局部性/COT 的联合优化，不在本阶段声称完成 U1-E。

## 4. 代码及实测

变更八个文件：gmmr/adapters/update.py、core/runtime.py、core/transaction.py、execution/page_output_plan.py、planning/completion.py、planning/update_runtime.py、storage/staging.py、tests/planning/test_completion_reservation.py。
来源：锁定 Core CI dist artifact + U1-A 源码重建；本地测试版本八个 Git blob 与实现提交完全一致；追加 CUDA 用例的最终测试 blob 也与 GitHub 一致（05d974addfc7488b981b4c492076ffaa8f7c2e54）。
环境：Python 3.13.5、NumPy 2.3.5、pytest 9.0.2、PyTorch 2.10.0+cpu；CUDA unavailable。
- python -m compileall -q gmmr：PASS。
- python -m pytest -q tests/planning/test_completion_reservation.py：10 passed, 1 skipped in 1.78s。
- python -m pytest -q tests --ignore=tests/test_api_freeze.py：38 passed, 2 skipped in 4.59s（含新增与 U1-A，不能相加）。
- 新增测试覆盖尾页、并发事务存储/metadata 竞争、拒绝非法 coverage、旧版本、CAS conflict、真实 allocator 碎片、对齐、W 只分配一次、第二 tile 故障回滚、未知 transfer 后保持占用。
- CUDA 专项测试已编写但因 CPU PyTorch 跳过，不是 GPU 验收结果。
- 当前沙盒是发行包测试子集，先前 API-freeze 的 8 项因缺少规范文档失败；未运行完整仓库回归。

## 5. 真实 GPU 环境验收

在已有正确 CUDA PyTorch 的环境中，从 Core 开发分支取得精确提交：
```bash
git clone --branch integration/u1-payload-reservation https://github.com/AURORAIST/gmmr.git gmmr-u1
cd gmmr-u1
git checkout --detach 0a0820784d2e521c869d87197ffb26b2deded898
python -m pip install -e '.[dev]'
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"
python -m pytest -q tests/planning/test_completion_reservation.py tests/storage/test_payload_reservation.py
python -m pytest -q tests
```
记录环境、实际通过/跳过/失败数。完整仓库 pytest 未执行之前不宣称全量通过。新 CUDA 用例使用真实非默认 stream、第二 tile 故障、旧 snapshot、COT 开关及实际 W 归还；超显存 4 GiB/1 GiB 与动态更新模式在 U1-F 另验收。

## 6. 仍待完成

- U1-B/C/D 已有一个可运行的联合基线，但仅限显式启用的固定布局一次写 D0；普通 legacy 路径不自动使用 E；MemT caller-owned 多次 subset staging 未接入。
- 真实物理 SSD/Host/pinned 承诺、跨事务共享 W、增长/稀疏/relayout 的完整预算、原双槽执行与 COT 联合保护仍未实现/验证；不能宣称完整 Completion Envelope。
- 下一步 U1-E 将现有 VABP/VE-VABP 与双槽及 COT 的可选 O 空间接入 W/E 边界；保留上述单槽路径作为正确性退路。U1-F 再完成实际 GPU 和完整仓库回归。没有合并稳定分支或更新正式 MemT core 依赖。
