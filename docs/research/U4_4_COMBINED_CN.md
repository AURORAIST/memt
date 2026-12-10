# U4.4：统一执行路径（第一步）

修正真实 CI 发现的 U4.1a 测试前提：租户 Host floor 必须足以承载被测 PageVersion，否则
Host admission 合法拒绝，不能断言 cache hit。保留实际 quota 检查。

在单 Grant 模型下，Head VABP 可选同一 writer 的至多两个独立 Head 一起交给
protected pipeline。另一个 sample 有严格更低预测成本时不扩组；每次组后重新观测。
Query 仍单 Head；跨事务的两个 Head 不共用一个 Grant。COT 仍每 Grant 至多一个可选
输出。实验 Worker 参数 coordinated_batch=True, coordinated_resident_query=True,
coordinated_head_vabp=True, coordinated_pipeline_depth=2, coordinated_cot=True。
组合尚未经过真实 GPU 验收，不是已交付的服务配置。

Update 必需窗口分配失败时逐个安全回收而非全量 flush。租户额度不足只回收本租户未绑定的
驻留页/候选页；物理碎片或容量不足可回收其他租户未租用且未授权的正式副本。
优先保留当前输入。每轮至少释放一个 extent，否则传播原错误，禁止无界空转。
Query 的冷回退也复用逐个回收，冷窗口可与已核对的驻留页/候选页共存，避免 COT 模式下旧空池检查拒绝合法读取。组合真实权重验证、服务参数及公平性分析仍待完成。
新增 Head 组选择回归，未取得执行结果前不得宣布通过。

CI 48338041516 的两个驻留用例未进入实际验证：MatrixDescriptor 缺少 layout。现补齐，并将显式驱逐断言改为逐个回收且 peer 保留的真实 allocator 回归；结果待新 CI。
