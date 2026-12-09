# U4.4：跨事务联合物理准备（cold baseline）

新增 native_group.prepare_native_group：复用同一 Runtime execution lock、StateCoordinator、PhysicalLedger、ProtectedWindow。
两条 lane 独立实际 HBM window；统一按 allocation ID / generation / owner / claim / bytes 审计，
然后一次 GrantGroup.authorize；只在成功后向调用方交付 Grant。第二条 lane 容量不足或快照失效，
前置窗口全部补偿，未经授权不能发起 kernel。已知取消、未确认工作采用原有 group 结算或隔离语义。

本阶段选择保守冷路径：每 lane 一个 window，禁止共享热页、额外候选输出、驱逐和额外 pinned staging。
单事务原路径不变。未接通 NativeDispatch / SessionService；尚未实现交错 launch/finish、
跨事务 pinned DMA overlap、自动回退以及独立 session publish。当前测试覆盖真实 CPU/CUDA allocator
准备、第二窗口拒绝、过期授权与未登记分配，不代表跨事务 CUDA kernel 已运行。
