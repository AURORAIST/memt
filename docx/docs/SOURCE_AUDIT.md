# Source audit ledger

## 1. Pinned references

- SGLang commit: `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`
- MemT commit: `4b08b5d54072b80221f22c912a0d560e02847295`

## 2. Verified MemT code facts

| File | Verified fact |
|---|---|
| `runtime/worker_sessions.py` | `create`, `begin`, `prepare`, `advance`, `fence`, `publish`, `abort`, `status`, `reset` exist |
| `runtime/worker_sessions.py` | `prepare` creates PreparedRequest and maps Query to Published / Commit to Candidate |
| `runtime/worker_sessions.py` | `advance` marks a full one-forward Commit receipt APPLIED |
| `runtime/worker_sessions.py` | `fence` retires matching requests and marks incomplete Commit receipt ABORTED |
| `runtime/worker_sessions.py` | `publish` rejects active requests and non-APPLIED receipts, swaps Candidate into Published |
| `runtime/state.py` | StatePool provides `take_slot`, `return_slot`, `ensure`, `release` |
| `runtime/service.py` | `prepare` validates lease/session, creates an internal RID, calls WorkerControl prepare, and forwards routed request |
| `runtime/service.py` | retained-KV Query validates acknowledged prefix and sends `session_params` |
| `runtime/service.py` | `finish` fences the request and verifies Commit receipt APPLIED |
| `runtime/service.py` | `publish` clears client KV context before worker publish |
| `runtime/control.py` | `_create` creates WorkerSessions state and conditionally opens native KV |
| `runtime/control.py` | `_prepare` delegates to WorkerSessions.prepare |
| `runtime/control.py` | `_fence` synchronizes control path, fences WorkerSessions and aborts native request IDs |
| `runtime/control.py` | `_publish` resets retained native KV before WorkerSessions.publish |
| `runtime/kv.py` | native KV reset currently uses close + open |
| `models/common/hooks.py` | wraps native model forward with MemoryRuntime begin/finish |
| `models/qwen/integration.py` | attaches hooks at QKV projection and output projection |
| `models/deepseek/integration.py` | attaches model-specific hooks at attention and output projection |
| `models/qwen/layer.py` | current packed GDN read/update kernels live in model layer implementation |
| `models/deepseek/layer.py` | current packed GDN read/update kernels live in model layer implementation |

## 3. Verified SGLang code facts

| File | Verified fact |
|---|---|
| `session/session_controller.py` | `open`, `close`, `_close`, and session request handling manage native Session lifecycle |
| `session/session_controller.py` | streaming close can be deferred while a request is unfinished |
| `session/streaming_session.py` | SessionSlot stores native KV record and lock; Session-specific cache continuation is implemented here |
| `mem_cache/unified_radix_cache.py` | delegates session-specific prefix match and finished request caching to StreamingSession before ordinary Radix tree behavior |
| `mem_cache/common.py` | `release_kv_cache` delegates finished request caching/release and frees remaining KV/Mamba resources |
| `managers/scheduler.py` | `handle_generate_request` distinguishes session requests and constructs Req |
| `managers/scheduler.py` | `abort_request` handles waiting requests and running request cancellation paths |
| `managers/scheduler_components/batch_result_processor.py` | `_handle_finish_state_updated_req` invokes native KV release for finished requests |
| `mem_cache/memory_pool.py` | HybridReqToTokenPool and MambaPool have their own native allocation/state layout, including Conv/Temporal and optional tracking/speculative buffers |

## 4. Design decisions derived from the code

1. Do not add a duplicate `WorkerSessions.advance()` to SGLang request finish.
2. Do not force every MemT session to allocate a StreamingSession.
3. Keep `req.session` native SGLang semantics separate from MemT request identity.
4. Keep MemT StatePool separate from MambaPool.
5. Preserve current `reset_kv` close+open behavior until its full native state coverage is tested.
6. Keep Radix Cache disabled in the initial correctness path, but retain StreamingSession where configured.
7. Keep current Atomic Commit guard until partial/multi-forward Commit semantics are explicitly implemented.
8. Make memory algorithm choices pluggable inside MemT, not in SGLang.

## 5. Unverified / must test

- Whether the pinned native close+open path releases every Mamba temporal/conv/ping-pong/speculative buffer for every supported model/configuration.
- Whether deferred StreamingSession close is fully observed before MemT reports close completion.
- Exact behavior for every Scheduler abort/retract/preemption path relative to MemT PreparedRequest.
- Exact per-layer downstream KV/Mamba dependency on injected Memory for each supported model.
- Whether CUDA Graph replay keeps all MemT metadata and State slot references valid.
- Whether the proposed model-adapter/strategy interface preserves fused GDN kernel performance.

## 6. Important version warning

Some earlier exploratory inspection used SGLang `main`. Do not copy APIs found only on `main` into the pinned MemT integration. The implementation must use the pinned SGLang commit above or explicitly update the baseline and redo the audit.
