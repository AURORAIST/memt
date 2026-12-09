# U4：有界多 Grant 状态机

StateCoordinator.choose_group(eligible) 是独立显式 SPI，不改变原 choose/authorize/start 路径。
一个 group 最多两个独立 native-update operation，同 worker epoch、不同事务与会话。
先按已有 DRR 选择第一项，扣除其上界得到 effective deficit，再选择第二项，不二次补充量子。
每条 lane 独立 ServiceLedger、event sequence、Grant ID、cancel 和 settle；汇总 service/raw
及 PhysicalLedger/TenantPool 仍唯一。所有真实 claims 在一次 authorize 内先完整校验再绑定，
不允许跨 lane 共享 claim，防止一个物理 extent 被两个事务错误释放。group start 需全部授权。
已提交的工作必须分别 fence；已知取消不影响另一 lane。未知完成保守冻结并隔离所有未结算
lane；不会假装退还资源或自动恢复。旧单 Grant API 在 group 活动期间拒绝新选择。
预授权失败必须由 provider 补偿所有真实 extents 后 abandon；无隐式资源释放。

本阶段只完成授权状态机与事件账本测试，不是跨事务 GPU pipeline。尚未将 NativeDispatch、
ResidencyAuthority、ProtectedWindow 或 SessionService 接入 group；尤其需要 group-aware
候选 handoff、物理租约、资源预分配以及分离 prepare/launch/finish 的两个事务执行器。
需真实 allocator/CUDA 故障注入后才可宣称跨事务执行。组内一条 lane 提前完成可以独立结算，
但此 SPI 尚不提供独立 session publish；未来 adapter 须明确发布边界。
