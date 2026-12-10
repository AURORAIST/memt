# U4.1e：跨 Sample Head 联合选择

## 执行路径
每个 Sample 只执行一次 Qwen/DeepSeek 投影与 WY 准备；每个独立 Head 保留固定 residual
索引和私有 writer。每轮从每个样本最多 ready_window 个未完成 Head 组成候选集，观察
绑定 Snapshot 的精确 PageVersion。HBM 命中成本 0、Host 命中成本 page_bytes、
冷页成本 2*page_bytes（两个逻辑搬运链路，不是时间）。选择后立即执行既有 Query /
protected Update Grant，再重新观察剩余候选。相同成本按样本轮转、Head 序号排序。
每个 Head 必须执行一次，层内完整覆盖后才 assemble residual，forward 完整后才确认写回执。

## 范围与成本
Worker opt-in coordinated_head_vabp=True，依赖 coordinated_batch 和 coordinated_resident_query。
本阶段限制双样本、合计 256 token，超限回退原 Sample 顺序，避免无界投影暂存。
投影/残差未计入 DevicePool，256 token 是保守实验限制而非完整模型显存证明。
真正 Grant 仍由既有执行器单窗口串行授权；成本排序不等同完整 tenant DRR 多候选授权，
也不保证节省搬运量。未做选择性窗口驱逐、异步流水线或 COT。未开放服务参数。

## 验收
新增选择器回归验证动态成本改变、有限窗口、无遗漏或重复。真实 checkpoint 脚本
--head-vabp 新增第四组 arm，比较原生 resident reference 与联合 Head 的输出和发布状态，
报告实际执行数、竞争选择数、搬运账本与 upload bytes；要求真实联合选择。U3 原三组
及故障测试保持不变。驻留故障隔离另需专门回归。实际 CI 未通过前不得宣称性能收益。
