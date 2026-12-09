# U4.4：跨事务执行前置边界

本提交只拆分 native window 的物理准备与 Grant 授权，保留原有单事务 prepare_execution 调用链。
prepare_resources 负责真实 window/staging/candidate 的分配；authorization_binding 输出实际 claim
身份与最新源快照检查，接口形状与 GrantGroup.authorize 一致，但仍使用单 selection，不宣称已接通 group。
候选 handoff 通过 StateCoordinator.candidate_is_authorized 检查精确 owner、claim、Grant ID 和 lane
状态，而非只依赖全局 _grant。未启动、已退休、未知、错误 owner 都不能 handoff。

跨事务仍需修改 NativeDispatch 的选择边界、建立两 lane 共同的物理审计与预留补偿机制，
将 ProtectedWindow launch/finish 调用交错化并解决 pinned staging/stream、取消及独立 session publish。
现有 ResidencyAuthority.assert_tracked 是静止边界检查，不能在第二 lane 准备时直接重用。
本提交不提供跨事务真实 CUDA 重叠，也不把单事务双槽测试当成跨事务验收。
