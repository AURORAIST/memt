# U1-E/F — W/O 保护执行、联合调度及验收记录

日期：2026-12-09
状态：U1-E 初始实现与 CPU 验证完成；U1-F CPU 缩比验收完成，完整仓库回归和真实 CUDA 待执行。未合并稳定分支。
- GMMR 分支：integration/u1-payload-reservation
- 前置：0a0820784d2e521c869d87197ffb26b2deded898
- 本次代码：2d466b068fcfe1d9ae194aafcb7eadbc315460eb
- https://github.com/AURORAIST/gmmr/commit/2d466b068fcfe1d9ae194aafcb7eadbc315460eb

## U1-E 实际实现

保留显式 protected_window 模式，允许 schedule=fifo/vabp/ve-vabp 与 pipeline_depth=1/2，不支持 named scratch。D0 固定布局、独立完整 Page 写入、每页一次的边界不变。

1. W 使用原 DevicePool 实际 allocation；所有合法 Tile 的冷路径工作集在执行前核对。已驻留输入不改变必要 W 的保护。
2. O 输出从同一 pool 当前真实空闲空间申请独立 allocation，不能通过 eviction 抢占 W；O 不足时直接在 W 中计算，禁止转移 W 的所有权。只有输出已完成、事件已退休、完整 Page 已写入原 PackedStagingStore 且 receipt 验证后，才复用现有 _retain_backed_output 和原 COT post-commit adoption。失败/拒绝保留则冷发布或释放；retained_outputs 表示私有候选接管次数，不自动等于最终 adopted 数量。
3. 真实版本命中通过 try_lease_valid 原子获得 PageDeviceLease，不发起隐式上传，UPLOADING 不算 ready hit；miss 使用 W 的冷路径。原 VABP/VE-VABP 候选迭代器以真实 W 可行性取代乐观自由空间检查，按 VALID 版本缺页成本排序；仍限制合法变更坐标和早期调度去重。调度元数据从提前取得的额外额度内使用；预留不足时执行前退回 FIFO。
4. 请求 depth=2 时先保护必要 W，再尝试实际分配独立第二槽；同时获取必要 Host staging 固定槽与额外规划元数据。CUDA 模式使用现有 PinnedHostStagingPool、DeviceLease 的异步 H2D/D2H、compute/copy stream 与事件依赖；CPU 使用同步 backend 模拟所有权，不是 DMA overlap 测量。可选资源不足在首个 Kernel 前回退 depth=1。启动之后出现故障走 rollback，不能重复执行掩盖错误。
5. 所有窗口和在途 staging/lease 都由 transaction cleanup owner 持有；未确认 fence 不释放窗口与额外元数据。ProtectedExecutionReport 记录实际深度、调度模式、命中、retained output、fallback_reason。旧非保护路径仍保留。

## U1-F 真实测试证据

本地环境：Python 3.13.5、NumPy 2.3.5、pytest 9.0.2、PyTorch 2.10.0+cpu，torch.cuda.is_available()=False。
源码来自已锁定 Core CI 发行包，经前置 U1-A/B/C/D 与本次修改重建；本次七个变更文件在提交前逐一验证 GitHub blob SHA 与本地文件一致。发行包不是完整仓库（目标 tree 有 68 个名称匹配 test 的 Python 文件）。

- python -m compileall -q gmmr：PASS。
- python -m pytest -q tests/planning/test_completion_reservation.py tests/planning/test_protected_oversize.py：20 passed, 3 skipped in 2.20s。
- python -m pytest -q tests --ignore=tests/test_api_freeze.py：48 passed, 4 skipped in 3.98s（包含上述 CPU 测试，不可相加）。
- python -m pytest -q tests：53 passed, 4 skipped, 8 failed, 15 subtests passed in 3.97s。8 项失败为发行包缺 docs/api_surface_v2.0.txt、docs/spec/v2.0/GMMR_Specification_v2.0.md 的 FileNotFoundError。已通过 GitHub 独立核对原始 freeze list、API reference、spec 的 SHA，69 stable + 36 experimental，stable API 文档无缺项，要求的 spec sections 无缺项；原始文件尚未完整物化到本地重跑，不能写成 API pytest 全通过。
- CPU 4 MiB 矩阵 / 1 MiB DevicePool，逐页导入与对照，16 Pages，验证第二 Tile 失败保留旧版本、实际两个窗口复用、成功提交、完整新旧版本、资源归还及 GC。通过。
- 新增真实 GPU 小规模双槽/非默认 stream/COT/rollback 测试；新增 opt-in 4 GiB float32 / 1 GiB DevicePool（256 Pages）超显存测试，要求真实 CUDA。当前跳过，没有声称 GPU overlap 或加速比。

## GPU 复现

在已有 CUDA PyTorch 的 GPU 环境，建议独立 checkout，保证临时存储有足够空闲空间（测试的逻辑 storage budget 为 12 GiB；运行前检查实际磁盘）。
```bash
git clone --branch integration/u1-payload-reservation https://github.com/AURORAIST/gmmr.git gmmr-u1ef
cd gmmr-u1ef
git checkout --detach 2d466b068fcfe1d9ae194aafcb7eadbc315460eb
python -m pip install -e '.[dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
GMMR_U1F_LARGE_CUDA=1 python -m pytest -q tests/planning/test_completion_reservation.py tests/planning/test_protected_oversize.py tests/storage/test_payload_reservation.py
python -m pytest -q tests
```

验收须确认 CUDA 用例确实运行且通过，而不是全部跳过。4 GiB/1 GiB 是状态矩阵与受管 state pool 大小，不是整张卡总显存消耗。性能 overlap 需要实际 timeline/测量另行验证。

## 尚未完成的边界

- 完整仓库 CPU 回归、真实 CUDA 及 MemT 模型接入尚未通过验收。
- 受保护路径仍限固定布局、每页写一次、D0；原动态增长/稀疏/relayout、分批 caller-owned staging 未纳入严格 E/W/O。
- W 目前为单次 managed update 真实保留，而非多租户跨 grant 持久共享 lane。Host staging 实际分配并按本次执行预算核对；尚无跨调用全局 Host/pinned reservation 证明。SSD payload 预算仍非操作系统物理空间预分配。
- 没有 SQLite、新 allocator 或额外资源 manager；没有把实验分支提升为 MemT 正式依赖，也未合并稳定分支。
- 下一步先执行本节 GPU/完整仓库门槛，再进入 U2 权益/实际成本账本与授权。遇到 GPU 错误以实际日志修正，不用 CPU 结果冒充真实 GPU。
