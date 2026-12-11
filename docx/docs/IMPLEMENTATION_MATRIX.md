# Implementation matrix

Pinned baselines:
- SGLang `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`
- MemT `4b08b5d54072b80221f22c912a0d560e02847295`

This matrix is intentionally conservative. It distinguishes source facts from proposed modifications.

## 1. MemT files

| File | Existing role | Proposed change | Do not change |
|---|---|---|---|
| `runtime/service.py` | lease, epoch, rank, request/control protocol | keep as external session/control authority; add close/reset acknowledgement handling if tests require it | do not duplicate WorkerSessions state |
| `runtime/control.py` | worker-side create/prepare/fence/publish/abort/close and KV bridge | preserve as coordination seam; make native KV reset vs full close explicit; make failure ordering idempotent | do not call SessionController close from its own close callback |
| `runtime/kv.py` | open/close/reset native streaming KV session | preserve `open_kv`; document `close_kv` as native-only; test `reset_kv` preserves MemT WorkerSessions | do not use `reset_kv` to close MemT Memory |
| `runtime/worker_sessions.py` | Memory session, PreparedRequest, Transaction, receipts | preserve core methods; add tests for idempotence, stale RID, abort/retract and slot safety | do not move `advance()` to SGLang result processor |
| `runtime/state.py` | GPU StatePool | preserve allocation; test ownership and no double release; add pin/refcount only if concurrency design requires it | do not merge with MambaPool |
| `runtime/executor.py` | Forward begin/layer/finish | retain lifecycle; route compute through strategy interface | do not move transaction publish into forward |
| `runtime/plan.py` | build StepPlan from ForwardBatch | adapt from current PreparedRequest source; avoid per-layer Session lookup | do not make it a second scheduler |
| `runtime/prepared.py` | Query/Commit grouping | preserve grouping and packed dispatch; add method-specific dispatch contract | do not encode GDN-only policy in generic grouping |
| `runtime/hooks.py` | SGLang integration hooks and stream synchronization | retain current control synchronization; avoid broad Scheduler monkey patches; add only required Request context binding | do not remove synchronization before event-based replacement is proven |
| `models/common/hooks.py` | model-forward lifecycle and warmup | retain `begin/finish`; make compute implementation injectable | do not put Session/Transaction logic here |
| `models/qwen/integration.py` | Qwen projection hooks and residual injection | keep model placement adapter; delegate memory compute to strategy | do not move model-specific projections into SGLang |
| `models/qwen/layer.py` | Qwen GDN compute and packed kernels | adapt current block as default GDN strategy; preserve fused kernels | do not split fused operations solely for abstraction |
| `models/deepseek/integration.py` | DeepSeek projection hooks and injection | keep model placement adapter; delegate compute | do not duplicate lifecycle |
| `models/deepseek/layer.py` | DeepSeek GDN compute | adapt as DeepSeek GDN strategy; preserve fused kernels | do not assume Qwen and DeepSeek projections are identical |

## 2. SGLang files

| File | Existing role | Proposed change | Priority |
|---|---|---|---|
| `session/session_controller.py` | native session and turn lifecycle | no mandatory change for initial integration; only add a dedicated external-context request path if prompt duplication is demonstrated | conditional |
| `session/streaming_session.py` | native KV/Mamba continuation | no Memory ownership; retain existing behavior | no change initially |
| `managers/req.py` | request state | add minimal MemT correlation context only if needed for traceability/metadata; not a second source of slot truth | conditional |
| `managers/scheduler.py` | request admission and abort | preserve existing MemT generate hook; audit abort/retract outcomes and propagate exact terminal reason | required audit |
| `managers/scheduler_components/batch_result_processor.py` | finish-state update and KV release | no duplicate `WorkerSessions.advance()`; add hook only if lifecycle telemetry/terminal reason is unavailable elsewhere | no change initially |
| `mem_cache/common.py` | `release_kv_cache()` | no Memory-specific free; preserve native resource release | no change |
| `mem_cache/unified_radix_cache.py` | session prefix delegation and ordinary radix cache | leave disabled in initial integration; later Memory-aware key/checkpoint design | deferred |
| `mem_cache/memory_pool.py` | native KV/Mamba pool | do not merge with MemT StatePool | no change |

## 3. Existing MemT functions to preserve

- `WorkerSessions.create`
- `WorkerSessions.begin`
- `WorkerSessions.prepare`
- `WorkerSessions.advance`
- `WorkerSessions.fence`
- `WorkerSessions.publish`
- `WorkerSessions.abort`
- `WorkerSessions.reset`
- `StatePool.ensure`
- `StatePool.take_slot`
- `StatePool.return_slot`
- `MemoryRuntime.begin`
- `MemoryRuntime.run_layer`
- `MemoryRuntime.finish`
- `prepare_group`
- model-specific `packed` kernels

## 4. Required behavioral clarifications

### Request completion
- `MemoryRuntime.finish(success=True)` advances a Commit receipt.
- SGLang result processing releases native KV/Mamba.
- `SessionService.finish()` fences the MemT request and verifies the receipt.
- Do not add a second receipt advance to SGLang finish callbacks.

### Native reset
- `reset_kv()` currently performs native close + open.
- It must be proven that this does not close the MemT WorkerSessions state.
- It must be proven that the native release covers all retained Mamba/conv/ping-pong state.
- If any of these fail, add a native-only reset helper at the existing SGLang cache/session boundary; do not add Memory release to SGLang.

### Session close
- Current MemT control close is the outer coordinator.
- Do not add a SessionController `_close()` callback that calls back into MemT close without a reentrancy/idempotency protocol.
- Deferred native StreamingSession release must be observable before reporting full close completion.

### Retract
- Do not classify every scheduler retract as a terminal abort.
- Commit atomicity currently requires exactly one full forward.
- Preserve this restriction until rescheduling/retry behavior is proven.

## 5. Proposed minimal Req context

Only add if the current RID-based correlation is insufficient for the integration:

```python
@dataclass
class MemTRequestContext:
    session_id: str
    internal_request_id: str
    operation: str
    transaction_id: str | None = None
    receipt_id: str | None = None
```

`WorkerSessions.requests[internal_request_id]` remains the authoritative PreparedRequest and slot mapping.
