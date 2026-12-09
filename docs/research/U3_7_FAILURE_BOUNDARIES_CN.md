# U3.7：联合前向失败边界

## 1. 私有提交与写回执

同批次各矩阵的 core commit 只发布到各自私有候选对象，不是会话级 publish。所有候选完成提交后逐个确认 WorkerSessions 写回执。若任一回执确认失败，已经确认的同批写回执也必须失效；否则外部可能发布一个来自失败模型前向的候选。

失败的联合前向（包括 finish(False)）将本批所有 commit receipt 标记 ABORTED，prepared request 标记 complete 防止迟到执行；不声称私有数据已撤销。候选依然由原事务持有，实际 HBM/Host/SSD 的回收走已有 fence、close、abort 和 GC。事务无法通过 prepare_publish 的回执检查。预执行 admission 失败仍走原有 cancel cleanup，不在此处伪造 GPU 工作失败。

## 2. 新增真实 CUDA 回归

注入第二个 write acknowledgement 异常，保证第一个确实已执行；验证两笔事务均无法 publish，随后 abort，两个已发布矩阵数值保持不变，资源可以重新使用。

## 3. 尚未完成

已知资源不足的独立请求延期/重试需要服务级准入与实际资源预留绑定；不能简单捕获任意 GPU 异常后继续执行。未知 GPU 状态仍全局冻结。在线取消、超时与持续竞争尚需单独回归。此提交不是 U3.7 全部验收。


## 4. 预执行资源隔离

服务 prepare 阶段物化必要的源/目标并打开真实 GMMR 私有 writer，完成整个事务的 SSD/metadata 预留。通过 prepared child 将同一个事务转交 forward，不重复预留。未运行的请求被 fence 时关闭 child 后才删除授权。已知容量不足返回 HTTP 429，commit receipt 被中止，调用者 abort 后重试；其他租户不随此请求进入失败前向。不是自动无限等待。HBM 窗口仍在执行时申请，未知 GPU 故障保持全局冻结。

## 5. 退休确认丢失

HTTP prepare 或 fence 的传输超时使会话 uncertain，保留其 FairAdmission permit；仅恢复 fence/abort 确认或确认会话不存在后返还许可。其他仍有许可的租户可执行。新增 timeout/cancellation 与恢复测试。真实在线取消、长期压力、HBM 配额的预授权仍须进一步验证。


## 6. HBM 与在线竞争验收

D0 服务模式要求每个租户拥有一个完整 Head 更新窗口的 HBM 保底（256 字节对齐的 input/output，无 managed scratch）。此保证避免在执行中依赖不稳定的 HBM 借用额度；同一物理窗口仍串行使用。未满足此配置直接拒绝启动，而不是超额承诺资源。直接嵌入 runtime 的调用者仍须提供正确的 HBM 权益配置。在线回归加入活跃 query 的 cancel、另一个租户继续运行、取消后原状态不变、8 轮联合模式竞争及排空后的 prepared writers/uncertain permits 检查。

以上代码待真实 GPU/HTTP CI 验收。长期 soak、自动排队重试及已启动的未知 GPU 故障恢复不应由本基线虚构支持。