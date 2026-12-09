# U4.1d：Update Grant 复用驻留输入（第一步）

NativeDispatch 从真实 pinned source plan 解析输入 PageVersion 集合。NativeWindowAuthority
仍预留足以执行冷更新的完整 ProtectedWindow；若权益或分配不足，先安全驱逐全部驻留页，
再重试一次，绝不在已开始的 Grant 中补充空间。正常情况保留驻留页。Grant 同时绑定
临时 window claim 与匹配版本、同租户、同 worker 的 resident claims，后者在 fence 后
解除 grant 绑定而不退休。ProtectedWindow 只允许借用被授权的 resident version，其他输入
沿用冷读路径。按真实借用的字节数扣减 H2D/CPU copy 结算；不改变 D2H 与 SSD 写回。
候选提交与原有 CompletionEnvelope 机制不变。未知执行同时隔离被绑定的输入和窗口。

该模式仍是 Worker opt-in coordinated_resident_query=True。全冷窗口仍有保守内存开销，
容量不足时全清空的策略有待改为选择性驱逐。当前还不是跨请求 Head 联合调度，也未启用
COT 和双槽流水线。新增账本单测和 CUDA Worker 回归：已预热的输入在 commit 时 H2D
和真实 upload 计数不增长，状态发布后数值正确。测试尚待 CI。
