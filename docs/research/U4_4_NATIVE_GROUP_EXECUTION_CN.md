# U4：跨事务 protected page 执行器
stage_native_group 复用既有 UpdateAdmission / FIFO / ProtectedWindow / GrantGroup。每 lane 一个 window，
每轮最多 launch 两个独立事务的 page，再逐 lane finish，按真实工作结算。CUDA 每 lane 独立 compute
stream 与已有 pinned staging/H2D/D2H，slot 数为 1；所有 HBM 与 pinned claims 启动前统一授权。
CPU 仅验证顺序与两个未确认事件；不能作为 CUDA overlap 证据。资源不足在启动前拒绝，尚无自动回退。
事务范围为固定几何、已预留的全页写集合，所有读取为 immutable snapshot；只 stage 不 commit。
跨事务热页共享、多候选 COT、NativeDispatch/SessionService 接入与真实 Nsight 时间线均未完成。
