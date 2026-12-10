# U4.5：同预算真实模型消融验收

## 已有证据与修复
U3 基线 bf853c0 的真实 RTX 5090 CI 48336160166 完成 654 tests、125 subtests，
100 轮联合 HTTP / 300 重建提交通过；DeepSeek checkpoint 未配置。U4 历史 GPU
48341117420 报告 7 failures，四项 pipeline 用例因未调用 transaction-wide
reserve_update_pages 被正确拒绝，其他三项是此前 Host 权益和 LayoutDescriptor 缺失。
本次修复 pipeline / COT 测试的事务前提，保留实际保护检查。

## 消融矩阵
所有六组使用同一模型、两租户、两轮、相同输入和联合 forward；HBM、Host payload、
Host entitlement、pinned、SSD 预算完全一致。以 U3 joint 为同预算比较基线；
原生 resident MemT 是数值 oracle，不是同预算性能基线。
- U3 joint: 无 U4 优化
- residency: 只启用版本驻留
- residency_vabp: 驻留 + Head 选择
- pipeline: 只启用双槽
- residency_cot: 驻留 + COT
- combined: 三者组合

初始宽松预算 HBM = max(2*(state_bytes + 6*page_bytes), 4096)，保证有机会触发
优化，不代表受限显存性能结论。Pinned = 4*page_bytes，每个 arm 都预留该预算。
报告实际逻辑 H2D/D2H、resident hits/upload、adoption/reclaim、pipeline groups、
peak managed HBM 及同步 workload wall time（包含状态 capture、fence，不是完整
模型生成）。强制检查每个启用机制实际触发、所有输出/已发布状态与 oracle 对照、
预算完全相同。失败直接阻止 CI 通过。不能把逻辑字节等同 PCIe 流量或实测重叠。
重复实验轮转顺序；一次 CI 只证明正确性与激活，不作为统计性能结论。

## 复现
使用现有 runner venv，项目根目录执行：
```bash
PYTHONPATH="$PWD/src:$PWD:$PWD/memt/inference:$PWD/components/matrix_memory" \
  "$MEMT_CI_PYTHON" tests/inference/integration/coordinated_checkpoint.py \
  --checkpoint "$MEMT_MODEL_PATH" --output /tmp/u4-ablation.json \
  --u4-ablation --u4-repeats 3
```
CI 默认一轮消融，复用同一个 checkpoint artifact，不增加独立 GPU job。
仍需更紧 HBM 预算/多层长时 workload、CUDA trace 实测 overlap、正式 SGLang
参数及 HTTP 压力验证。当前不宣称加速或完整 U4 验收。
