# U3 — 新统一包基线迁移与实际执行窗口接入

日期：2026-12-09
范围：U3 初始增量，不代表真实模型多用户服务已完成。

## 仓库与来源

用户要求仅提交 AURORAIST/memt main，并参考 integration/v3.4-unified。
实施中发现该分支改为独立重构历史，HEAD fc11399b44e6b779a8421e83a64510137aecc759；旧 main 249a9259c7f99003d5f253552f413ad6f5fe77a2 与其无共同祖先。新版已统一为 src/memt_stack/{matrix_memory,snapshot_store,inference,training}，并已有 Head Page adapter、external storage、native VABP 路径。采用两父提交，保留双方历史，以新版树为基线，不再复制旧包结构，不强推或删除分支。仅 main 发生变更。旧 main 的 14 份研究文档移动到 docs/research，原文历史引用保留。

迁移 U1：从 GMMR 2d466b068fcfe1d9ae194aafcb7eadbc315460eb 相对于 fa4101d 的 13 个文件变更，所有既有源文件逐 hunk 严格匹配新版内容后应用，新增文件和测试改为 memt_stack.matrix_memory 命名空间。迁移 U2：以旧 main 的 c8e47f3/749b98a 变更修复新版 tenancy，新增 state_coordination 和专项测试。保留新版其它源码、原 CI 配置和服务入口。无外部 GMMR 新依赖。

## 新实现

matrix_memory_window_provider.py 提供 WindowRequest、WindowIO、MatrixMemoryWindowProvider：
- 从完整 eligible 集合调用现有 StateCoordinator.choose；只接受同一 provider 的有界候选，准备后需要可信调用者重新验证版本。
- 实际从现有 DevicePool 分配，使用 pool_id/allocation_id/generation/byte_length 构造 PreparedReceipt。准备失败时按已知无 allocation 或 unknown 区分处理。
- 授权后才能发起同步 write/read/compute；先提交 work bound，再执行；kernel 使用实际 DeviceLease.use_on，等待 lease retirement 后确认。CUDA transfer 为逻辑 payload byte，CPU allocator 模式记 host copy，state work units 由可信 adapter 提供；不是物理总线流量、GPU 时间或 FLOPs 计量。
- 正常 finish 后真实 close/reap，检查 has_allocation 为 false 才发 RetirementReceipt，再实际结算。异常冻结并保留 claim，显式 close_failed_window 仅清理物理窗口，不退款、不解冻。
- 独占 DevicePool 的同步 window-only 适配，禁止 COT 和外部 allocation；不计持久 root、Host/SSD backing、模型 scratch，非完整 strict provider。未经完整接入不打开生产路径。没有修改模型数学、服务 factory 或 WorkerSessions。

## 测试证据与限制

沙盒直接 clone GitHub 失败（DNS），使用此前已验证的本地 U1/U2 源码、原协议异常类型与新命名空间重建隔离测试环境。Python 3.13.5，CPU PyTorch 2.10.0+cpu。
- compileall src：通过（隔离）。
- U1 的 payload reservation、completion、protected oversize 与 U2 专项、U3 window provider 联合：72 passed, 4 skipped in 2.01s。
- U3 新增 5 CPU 测试及 1 CUDA 用例，验证两租户交替实际窗口计算/积分、kernel 故障保留、超界拒绝、非跟踪 allocation 拒绝、旧版本检查拒绝时补偿；CUDA 跳过。
- U2 和 U3 文件、U1 新增测试与 completion.py blob 与本地重建版本一致；U1 既有源文件以新版源代码为底应用补丁，未宣称与旧环境字节完全相同。完整新树尚未在本地执行，CI/lint/真实 GPU 结果待查。
- 新版 MemoryRuntime 明确禁止 external_storage 同时使用现有 tenancy；新桥接不绕过该 guard。需继续完成全事务真实 E/W/O、root 与 Host/SSD 账本、native forward 合法 scope 及会话发布，才能启用多租户严格模式。不能将独立窗口验收称为真实模型服务验收，也不能直接进入 U4 性能结论。

复现（新版统一根目录、已有适当 Python/PyTorch 环境）：
```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests/matrix_memory/planning/test_completion_reservation.py tests/matrix_memory/planning/test_protected_oversize.py tests/matrix_memory/storage/test_payload_reservation.py tests/inference/runtime/test_tenancy_accounting.py tests/inference/runtime/test_state_coordination.py tests/inference/runtime/test_matrix_memory_window_provider.py
```
完整回归使用新版 CI 和 Makefile；真实 CUDA 必须确认用例实际执行，而非跳过。
