# U3.4：SGLang 多租户就绪请求调度

## 目标

允许多个租户请求同时进入 SGLang 的 waiting queue，再由 SGLang 原生调度边界公平选择下一条 MemT 请求。当前 GMMR native forward 仍然一次只执行一个 MemT sample；本阶段不开放同一 forward 的多写者，也不把多个请求并发塞进一个模型前向。

## 调度路径

```text
HTTP MemoryRequest
  -> FairAdmission(capacity=max_sessions_per_rank)
  -> SGLang waiting_queue
  -> TenantReadyScheduler（FIFO / tenant round robin）
  -> SGLang PrefillAdder（一次只放行一个 MemT request）
  -> ModelRunner / MemoryRuntime（单 sample）
  -> StateCoordinator Grant（Head Page 级授权）
  -> GMMR transaction / atomic publication
  -> worker retirement fence
  -> release FairAdmission permit
```

## 关键约束

1. HTTP 层可同时持有多个已准入请求，但每个 session 仍然独占 busy lease。
2. Worker scheduler 只在 `get_new_batch_prefill` 边界选择下一条 MemT 请求；每租户 FIFO，租户之间轮转。
3. 若 running batch 已含未完成的 MemT 请求，其他 MemT 请求继续留在 waiting queue。
4. 只有请求确实进入 `batch_to_run` 才计入已调度次数；若 SGLang 暂时无法调度该请求，则只推进选择游标，让其他租户先尝试，该请求仍留在本租户 FIFO 队首等待重试。
5. 无法验证的 prepared request / tenant identity 不会绕过 selector。
6. `max_running_requests=1` 保持不变，确保现有单 writer、单 sample 的 native transaction 合约不被破坏。
7. StateCoordinator 仍对实际 HBM window 和每个 Head Page 的工作事件授权、计量；ReadyScheduler 负责请求级公平次序，两者职责不同。

## 指标

- `memt_fair_queued` / `memt_fair_active`：HTTP 准入队列。
- `memt_ready_selected_total{tenant=...}`：SGLang ready queue 实际选中次数。
- `memt_ready_deferred_total{tenant=...}`：当前轮次无法调度、让出选择机会的次数。
- `tenant_ready_scheduler.last_tenant` 与 `scheduled`：worker 当前轮转状态。

## 明确不在本阶段范围

- 同一前向中的多个 MemT query samples。
- 多个 commit writer 同批执行。
- 并行 Grant / 多个同时活跃 HBM window。
- 非 MemT 请求与 MemT 请求之间的统一 DRR 公平策略。
- 多 GPU / DP 跨 rank 的全局公平。

这些限制保留到后续阶段；不能仅因 HTTP admission capacity 大于 1 就宣称 native forward 已经并行化。
