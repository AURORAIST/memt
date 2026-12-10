# U4.5：U4 服务入口接入（实验 opt-in）

U4 现有 Worker 路径通过 RuntimeConfig / launcher / create_state_runtime 接入 SGLang。
默认不开启，原 U3 行为不变。沿用 U3 单 rank、eager、关闭 radix 和 SGLang overlap 的约束。
内部双槽 DMA 不意味着 SGLang overlap scheduler 可开启。

在已可启动的 U3 joint 命令后追加：
```bash
--coordinated-resident-query \
--coordinated-head-vabp \
--coordinated-pipeline-depth 2 \
--coordinated-pinned-bytes 16777216 \
--coordinated-cot
```
以上 16 MiB pinned 是示例，实际至少四个 Head Page，并须保留 8*page_bytes pageable Host。
Head VABP 需要 coordinated-max-running-requests >= 2；COT 依赖 resident authority。
双槽 HBM 或 tenant entitlement 不足仍可回退单槽；没有保证所有请求实际启用双槽。
Pinned 包含于 Host payload，总 Host entitlement 仍保守限制为 (host-pinned)//2，
cache 与 staging 竞争该权益，不另外增加一份 Host 预算。
显式 --no-coordinated-resident-query / --no-coordinated-head-vabp / --no-coordinated-cot
可覆盖模型配置中的 opt-in。默认 profile 仍是 U3。

修复 reserve_native_update 对所有 COT 的旧拒绝：仅允许已配置统一 residency authority
的保护事务预留；未计账 COT 仍拒绝，执行时仍需合法 candidate Grant。
启动 identity 和 metrics 报告实际配置、pinned active、HBM peak、resident uploads 和 adoption。
新增非法组合、JSON roundtrip、真实 CUDA factory 与 pre-admission writer 测试。
本轮只是接入代码；完整 U4 GPU 回归、六组消融、在线 HTTP 正确性及性能验收仍未完成。
