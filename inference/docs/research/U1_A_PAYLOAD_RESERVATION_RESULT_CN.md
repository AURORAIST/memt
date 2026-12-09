# U1-A：DiskStore 受管 payload 容量预留 — 实现与验证
日期：2026-12-09
状态：底层原语已实现；新增 CPU 测试通过；尚未完成 Transaction/Completion Envelope 集成。
- Core 基线：fa4101d8c294612961d3e0fab36cdd8f18b3cfa7
- 实施分支：AURORAIST/gmmr:integration/u1-payload-reservation
- 当前 HEAD：a432aadfa3354c33c11fdb4860c205c93a5aa187
- 源码：https://github.com/AURORAIST/gmmr/blob/a432aadfa3354c33c11fdb4860c205c93a5aa187/gmmr/storage/storage.py
- 测试：https://github.com/AURORAIST/gmmr/blob/a432aadfa3354c33c11fdb4860c205c93a5aa187/tests/storage/test_payload_reservation.py

## 实际变更
DiskStore.reserve_payload(pack, transaction_id, upper_bytes) 在原 _pack_lock 内建立 pack-scoped token 与剩余承诺。append_to_pack(..., reservation=token) 核对同 pack/token，成功写入将 R 转为 A；失败截断验证成功则保留承诺；不确定容量时停止新分配。seal/abort 归还未消费承诺，release_payload 重复释放无副作用。普通 append、独立 page 写入与 pack compaction 均受 A+R<=B 约束；独立 page 写入检查与发布在同一锁下，避免期间被另一个 reserve 抢占。未创建第二 allocator，未引入 SQLite。
注意：当前事务身份只是 store 内的标签及 token 绑定，不是服务端 tenant authorization；旧 API 仍可走非预留路径。容量不确定时采用保守冻结而非完整 Q 账本。未证明所有异常/恢复路径。独立 page I/O 锁范围扩大，其并发性能后续测量。

## 实测证据
沙盒不能直接克隆 GitHub（DNS 不可用），通过已锁定 core 的 CI run 48216769506 下载 dist artifact 16243657096，解包 gmmr-2.0.1.tar.gz，重建提交改动。git hash-object 核对源码 ce92ee6b6b9155a5f029fa98cec191a66678e283，测试 f2830ba0145b12d977a8d28f665964ce3bcfa23f，与 GitHub blob 一致。
Python 3.13、numpy 2.3.5、pytest 9.0.2；CPU 文件 I/O。
- python -m compileall -q gmmr：通过。
- python -m pytest -q tests/storage/test_payload_reservation.py：11 passed in 0.12s。
- python -m pytest -q tests --ignore=tests/test_api_freeze.py：28 passed, 1 skipped in 3.60s（包括新增 11 项，不可相加）。
- 新增第 11 项之前运行发行包所有 tests：32 passed, 1 skipped, 8 failed, 15 subtests passed。8 项失败均是发行包缺少 docs/api_surface_v2.0.txt 或 docs/spec/v2.0/GMMR_Specification_v2.0.md 导致 FileNotFoundError。不能声称全量回归通过；发行包只含少数仓库测试文件。真实 CUDA 未验收。

## 下一步
在同一开发分支接入 PackedStagingStore 与 Transaction 的 opt-in 固定 geometry 全页一次写路径，计算合法 write set 的最大 payload，绑定 token、commit/rollback 生命周期，先完成 transaction 级测试。再补 metadata、W 真实保护与 COT；最后才有完整 E/W/O。还需独立验证 SSD 实际预分配能力；现有受管逻辑 payload 承诺并非 OS 物理空间保证。不得合并到稳定分支或更新 MemT 的正式依赖，直至完整仓库回归与所需 GPU 验收。
