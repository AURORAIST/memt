# U4.5：VABP 与双槽联合调度

stage_native_group 新增 schedule=fifo|vabp|ve-vabp 与 bounded ready_window。默认 vabp。
两个 Grant 仍由 DRR/GrantGroup 选择；VABP 不替代租户公平调度，只负责每条 lane 内的 Page/Tile 顺序。
每条 lane 的候选成本使用该 lane 在联合授权阶段实际获得的 authorized_input_versions，
而不是 ResidencyManager 全局 VALID 集合。跨 lane 对同一 PageVersion 的独占 claim 绑定后，
未获得 claim 的 lane 将该页按冷输入估算，避免虚报命中和低估搬运成本。
VABP 使用现有 observe_resources / choose_ready / DeferredReadyWindow；VE-VABP 的 resident
consumer discovery 同样受 lane 授权集合限制。ready_window 有界，候选仍通过 ProtectedWindow
串行逐页完成；每轮两个 lane 各提交一个候选以填充双槽，随后分别 finish/confirm。
NativeGroupReport 记录策略、ready_window、估算搬运字节、实际搬运字节与调度器耗时。
CPU 只验证选择顺序和记账；CUDA overlap 及真实端到端性能仍待 CI 与 Nsight Systems 验证。


VE-VABP 在组执行中显式预留每 lane 的 discovery / early / deferred 元数据额度；预算不足时在启动前退回 VABP，并在报告中给出 fallback_reason，不把退化路径记作 VE-VABP。