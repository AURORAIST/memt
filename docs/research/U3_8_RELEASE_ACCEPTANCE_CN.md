# U3.8：收敛与交付验收

## 交付范围

U3 保留一个真实状态 DevicePool、单 HBM Head 执行窗口、独立私有候选事务与可信服务端租户身份。SGLang 多样本联合前向不等于 GPU Kernel 并行，也不是跨 Head 的成本感知联合调度。已知容量不足采用 429/abort 后重试；未知 GPU 状态隔离并冻结。HTTP 租户身份映射不是外部认证系统。

## 验收证据

- 固定 SHA 的 Python 3.11/3.12/3.13 unit 与 lint、Inference GPU、protected CUDA 回归必须通过。
- Qwen 真实训练权重单/联合记忆层 oracle 必须零误差，故障注入后已发布版本保持不变。
- 串行和联合真实 HTTP 必须验证并发竞争、在线取消、撤销写入、独立状态及所有关闭后的权益/实际资源归零；联合模式必须真实发生联合前向。
- 同一次 CI 的 checkpoint/HTTP JSON 由 check_u3_evidence.py 检验 SHA 和 run ID，拒绝缺失或过期证据。
- DeepSeek 真实训练记忆层 oracle 及至少 100 轮竞争回归属于扩展门槛。没有 checkpoint 或未运行扩展轮数时，full_u3_evidence_passed=false，不应宣布完整验收。100 轮不是长期运行可靠性的充分证明；完整 DeepSeek HTTP 部署尚需单独验证。

## 当前已知结果（不是本提交的测试结果）

历史 2782f51 的 GPU 推理回归 648 passed；b858d78 的 Qwen 单/联合 checkpoint 最大误差 0，但 HTTP 断言失败。d271881 的 U3.6 joint HTTP 步骤已 success，CPU lint 未通过。19e8ffd 的三个 Python CPU/Lint 作业通过，GPU 当时排队。最终交付必须以本次完整运行结果为准。

## 部署与复现

见 scripts/ci/README.md 的 U3 coordinated acceptance。推荐先使用串行模式，确认同 SHA 的 release evidence 后再开启联合模式。U4 的 residency/VABP/pipeline/COT 优化与 U5 的持久化恢复不纳入本阶段。

## 扩展回归补充

100 轮联合 HTTP 扩展模式每轮重新创建三会话的相同逻辑记忆并执行真实 commit/publish（共 300 次重建提交），随后并发读取并比较原始确定性输出。逐轮记录 HBM、Host、SSD、候选预留和不确定许可；SSD 必须保持在初始稳定占用，不能只在最后 close 后归零。验收脚本逐个验证 session/round/tenant，而不是只比较请求数量；新增独立 CPU 单元测试验证错误证据被拒绝。扩展模式不是纯查询吞吐 benchmark。

最终 GPU CI 的 joint HTTP 作业显式固定为 100 轮，且 release evidence gate 要求扩展回归通过；仅 DeepSeek 真实训练权重仍取决于 Runner 环境配置。单独运行本地 HTTP 脚本仍可使用默认 8 轮快速诊断。此修改只调整验收配置，不改变运行时。
