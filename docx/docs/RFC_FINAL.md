# RFC: MemT × SGLang lifecycle integration and pluggable memory methods

**Status:** Design proposal for implementation review  
**SGLang baseline:** `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`  
**MemT baseline:** `4b08b5d54072b80221f22c912a0d560e02847295`

## 1. Goals

1. Reuse existing SGLang Session, Request, Scheduler, ForwardBatch, KV and Hybrid execution machinery.
2. Reuse MemT StatePool, WorkerSessions, transaction, receipt, fence, publish and MemoryRuntime behavior.
3. Avoid a parallel scheduler or a second implementation of Session/Request lifecycle.
4. Separate memory algorithm choices (state representation, read, update, fusion) from SGLang lifecycle code and from MemT transaction ownership.
5. Preserve correctness when native KV/Mamba state is affected by a Memory version change.
6. Keep ordinary Radix Cache disabled for the initial correctness path while preserving StreamingSession KV continuation where configured.

## 2. Non-goals

- Replacing SGLang Scheduler or UnifiedRadixCache.
- Merging MemT StatePool with MambaPool.
- Moving GDN kernels into SGLang HybridLinearAttnBackend.
- Enabling same-session concurrent commits in the first integration.
- Enabling speculative commits before accept/rollback semantics are implemented.
- Enabling Commit prefix-cache hits without a matching memory-state checkpoint.

## 3. Existing ownership boundaries

| Resource/object | Owner | Responsibility |
|---|---|---|
| MemT service session | MemT SessionService | Lease, TTL, epoch, DP rank, client protocol, context IDs |
| GPU Memory session | MemT WorkerSessions | session-to-published-slot mapping, transaction and request records |
| Memory tensors | MemT StatePool | allocate, copy, clear and release memory state slots |
| Native session identity | SGLang SessionController | optional native session / turn / streaming identity |
| Native KV/Mamba session record | SGLang StreamingSession via cache | native KV and Mamba continuation resources |
| Per-operation execution | SGLang Req/Scheduler | scheduling and request retirement |
| Memory execution | MemT MemoryRuntime and model hooks | forward-scoped memory execution and model-layer integration |

Do not merge these objects into a single Python object. Reuse a common session ID and explicit control messages across process boundaries.

## 4. Session integration decision

MemT SessionService remains the public control-plane authority. WorkerSessions remains the GPU Memory lifecycle authority. SGLang SessionController is used only when native SGLang session semantics are needed, especially `retain_kv`.

Do not force every MemT session to create a StreamingSession. A non-retain-KV MemT session must not allocate native streaming KV/Mamba resources solely to obtain a session identifier.

For `retain_kv=True`, preserve the existing `open_kv()` path and its StreamingSession behavior. Keep native session identity separate from MemT operation identity.

### 4.1 Close

Keep the existing MemT control path as the outer close coordinator:

`SessionService._close -> WorkerControl._close -> (native KV close if retained) -> WorkerSessions.reset(close=True)`

The implementation must make the close operation idempotent and must not call back recursively from `SessionController._close` into MemT close.

If native StreamingSession close is deferred because a request still owns the KV record, MemT must not report complete resource reclamation until the deferred native release is confirmed. This behavior must be verified in the pinned SGLang version.

### 4.2 Publish and native KV reset

Do not conflate native KV reset with MemT session close.

The current MemT `reset_kv()` is implemented as native `close_kv()` followed by `open_kv()`. In the current architecture this can preserve MemT WorkerSessions because the Memory session is managed separately.

For the first integration, preserve this known behavior rather than inventing a new native reset primitive. Add explicit tests that native reset does not call `WorkerSessions.reset(close=True)` and does not delete the MemT service session.

Before publishing a new Memory version, all requests using the old version must be fenced. If retained native KV/Mamba state is conditioned on the old Memory version, reset that native state before the new version is made visible. If reset fails, publish must fail and the transaction must remain recoverable.

## 5. Request integration decision

Keep the existing MemT request protocol and preparation path:

`SessionService.prepare -> WorkerControl._prepare -> WorkerSessions.prepare`

Keep `WorkerSessions.prepare()` as the authority that validates the MemT session, enforces the active-request constraint, selects the Published or Candidate slot, and creates `PreparedRequest`.

If a MemT context is attached to SGLang `Req`, it is a correlation/diagnostic handle only. It must not become a second source of truth for slot ownership. Suggested minimal fields:

- `memt_session_id`
- `memt_internal_request_id`
- `memt_operation`
- `memt_transaction_id` (optional)
- `memt_receipt_id` (optional)

Do not use `req.session` as a generic MemT session marker. SGLang `req.session` controls native Session/StreamingSession behavior. A MemT Commit must not accidentally enter native StreamingSession continuation.

For `retain_kv=True` Query, continue using the existing `session_params` path and acknowledged token-prefix validation. Do not run SGLang's automatic turn concatenation on a MemT externally managed complete prompt unless the caller explicitly requests native session continuation.

## 6. Request completion and receipts

The current MemT design updates Commit receipts in `MemoryRuntime.finish(success=True)` by calling `WorkerSessions.advance()`. This remains the sole authority for marking a commit APPLIED.

Do not add a second `advance()` call to SGLang's Request Finish or KV release path.

SGLang's normal result processor and `release_kv_cache()` remain responsible for native KV/Mamba resource retirement.

MemT `SessionService.finish()` remains responsible for its request fence and checking the receipt before reporting successful completion.

Distinguish:
- normal request completion;
- request abort before execution;
- forward failure;
- scheduler retract/preemption that may be retryable;
- GPU work still in flight.

A retract must not be treated as a permanent abort unless the pinned scheduler path confirms the request will not be rescheduled. The current MemT single-active-request and atomic-commit constraints should remain in force until retry semantics are tested.

## 7. Forward integration

Preserve the existing MemT forward lifecycle:

- `MemoryRuntime.begin(forward_batch)`
- `MemoryRuntime.run_layer(...)`
- `MemoryRuntime.finish(success)`

Preserve `StepPlan`, `PreparedGroup`, and `compute.packed()` where possible.

The integration may add a compact MemT context/metadata field to the SGLang `Req` or `ForwardBatch`, but it must not move Session lookups into every layer or every token. Forward metadata must be prepared from the already-authorized `PreparedRequest` records.

The current model hooks wrap native model forward and invoke MemoryRuntime. Keep that boundary. Do not add GDN-specific logic to SGLang `HybridLinearAttnBackend`.

## 8. Native KV, Mamba and Memory state

These are independent physical resources with potentially dependent validity:

- Full Attention KV: native SGLang KV pool/cache.
- Mamba/linear-attention state: native SGLang MambaPool and associated buffers.
- MemT Memory state: MemT StatePool.

Do not merge their allocators or ownership semantics.

A Memory version change can invalidate native KV and recurrent state if Memory injection changes hidden states that feed those states. The conservative initial rule is to reset all native state associated with a retained MemT session at Publish.

The reset audit must include:
- Mamba temporal state;
- convolution state;
- ping-pong tracking buffers and cursors;
- speculative/intermediate state where enabled;
- session-owned KV records and cache references.

Do not claim the existing `reset_kv()` covers every item until this is verified against the pinned source and a runtime test.

## 9. Radix Cache

Keep `--disable-radix-cache` for the initial correctness integration.

This does not imply disabling StreamingSession: in the pinned architecture, UnifiedRadixCache delegates Session-specific prefix matching and finished-request retention to StreamingSession before ordinary Radix-tree handling.

Future Memory-aware cache identity must include a stable Memory identity/fingerprint and model/cache namespace, not merely the Session ID. Cross-session sharing is permissible only when the actual Memory-conditioned computation is equivalent.

Commit prefix hits require a matching Memory State checkpoint. KV-only prefix reuse is insufficient when the skipped prefix should have advanced recurrent Memory state.

## 10. Memory algorithm decoupling

The SGLang integration must not contain algorithm-specific read/update/fusion code.

Within MemT, keep:
- WorkerSessions: lifecycle and transaction ownership;
- StatePool: physical storage and slot management;
- MemoryRuntime: forward-scoped orchestration;
- model adapters: model-specific layer/projection/injection placement;
- memory strategies: algorithm-specific read, update and fusion.

The current Qwen/DeepSeek GDN implementation remains the default strategy. Preserve fused kernels such as `packed()` and `packed_query_slots()`; the plugin contract must allow fused execution rather than forcing extra kernel launches.

Read, Update and Fusion should be independently replaceable when the state representation and model adapter permit it. A strategy cannot create/close sessions, allocate/free transaction slots, publish, abort or decide request retirement.

## 11. First implementation contract

The first code change should preserve current runtime behavior while introducing the minimal seam:
1. formalize the Memory method interface inside MemT;
2. adapt current GDN blocks to that interface without changing their kernels;
3. add explicit tests for the existing lifecycle and native reset behavior;
4. only then bind the MemT context into SGLang Req/ForwardBatch where it removes duplicated RID parsing or makes ownership explicit.

This order avoids a premature SessionController rewrite and avoids changing multiple lifecycle authorities at once.

## 12. Correctness invariants

1. Request never owns long-lived Memory state.
2. Commit writes Candidate, never Published.
3. Request Finish never publishes a transaction.
4. `MemoryRuntime.finish(success=True)` is the only place that marks the forward-applied commit receipt.
5. Fence precedes Candidate release or Publish.
6. GPU-in-flight slots cannot be reused.
7. Native KV/Mamba and MemT Memory have separate owners and release paths.
8. Publish cannot succeed if required native state invalidation fails.
9. Retract is not assumed to be Abort.
10. A Memory method cannot mutate Session/Transaction lifecycle.
11. A cache hit must preserve both KV and recurrent Memory-state consistency.
12. Worker epoch changes invalidate stale request/slot handles.

## 13. Open implementation gates

The following must be proven in the pinned repositories before merging:
- exact Scheduler entry and abort paths for prepared MemT requests;
- deferred StreamingSession release completion and how MemT observes it;
- whether native reset releases all Mamba/conv/ping-pong state in every supported model configuration;
- exact memory-injection dependency graph for Qwen and DeepSeek layers;
- CUDA stream/event ordering for fence and state reuse;
- model adapter/strategy interface can preserve fused kernel performance.
