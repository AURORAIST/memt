# MemT × SGLang regression and acceptance test plan

## 1. Test layers

1. Unit tests for WorkerSessions and StatePool.
2. Unit tests for Memory strategy contracts.
3. Integration tests for SessionService/WorkerControl/SGLang Scheduler.
4. Model tests for Qwen and DeepSeek adapters.
5. Cache and Hybrid-state lifecycle tests.
6. Failure/recovery tests.
7. Performance and CUDA Graph tests.

## 2. WorkerSessions tests

- create allocates exactly one Published slot.
- begin copies Published to Candidate.
- Query prepare points to Published.
- Commit prepare points to Candidate.
- active request blocks another request in the same Session.
- advance marks only a fully completed Commit APPLIED.
- advance rejects duplicate completion.
- advance rejects a count different from the full Commit length.
- fence removes matching PreparedRequest.
- fencing an incomplete Commit marks its receipt ABORTED.
- publish rejects active requests.
- publish rejects any non-APPLIED receipt.
- publish swaps Candidate into Published.
- abort releases Candidate and preserves Published.
- reset(close=True) is idempotent after a lost acknowledgement.
- a slot is not reused while a forward can still access it.

## 3. Service/control tests

- create with retain_kv=False creates Memory but no StreamingSession.
- create with retain_kv=True creates Memory and native StreamingSession.
- native `kv_reset` preserves WorkerSessions Memory.
- publish with retained KV resets native state before publishing.
- native reset failure prevents publish.
- close with retain_kv=False releases Memory.
- close with retain_kv=True releases Memory and native KV/Mamba.
- repeated close after lost response is safe.
- lease expiry does not silently destroy Memory.
- recovery fences before aborting an OPEN transaction.
- Worker epoch mismatch rejects stale operations.

## 4. Request lifecycle tests

- query request is prepared before Scheduler admission.
- commit request is prepared before Scheduler admission.
- internal RID prevents collision with reused public RID.
- normal SGLang request has no MemT context.
- MemT Commit does not enter native StreamingSession continuation.
- retained-KV Query uses exact acknowledged token prefix.
- normal completion does not advance receipt twice.
- forward failure does not mark receipt APPLIED.
- queued abort removes PreparedRequest.
- running abort waits for forward retirement.
- scheduler retract is not automatically classified as permanent abort.
- retry cannot apply the same receipt twice.

## 5. Forward tests

- MemoryRuntime.begin creates the expected StepPlan.
- all MemT layers receive the correct PreparedGroup.
- mixed Query/Commit batch maps to correct slots.
- multi-session batch never crosses state slots.
- Query never writes Published.
- Commit writes Candidate only.
- `finish(False)` does not advance a receipt.
- `finish(True)` advances a complete Commit exactly once.
- atomic Commit guard rejects cached prefix or partial input.
- model hook always calls finish in `finally`.
- pending residual must be consumed by the expected native projection.

## 6. StreamingSession and native state tests

With Radix Cache disabled:
- StreamingSession prefix continuation still works.
- finished Request parks the native KV record.
- next retained-KV Query restores the record.
- Session close releases native resources.
- MemT Memory survives native KV reset.
- native reset releases KV row and Mamba state.
- native reset releases Conv state and ping-pong tracking buffers.
- native reset does not double-free Mamba slots.
- reset followed by a new retained-KV Query rebuilds valid native state.

The Mamba/Conv/ping-pong release coverage must be verified for the exact model and configuration; do not mark these tests passed based only on code inspection.

## 7. Memory algorithm plug-in tests

- GDN strategy matches current baseline.
- fake strategy can be registered and selected.
- Read strategy can be replaced without WorkerSessions changes.
- Update strategy can be replaced without SessionController/Scheduler changes.
- Fusion strategy can be replaced without transaction changes.
- incompatible State Schema is rejected at startup.
- fused strategy preserves packed execution.
- no strategy can call lifecycle operations through its interface.

## 8. Cache tests

Initial configuration:
- Radix Cache disabled.
- StreamingSession enabled only when retain_kv is requested.

Verify:
- different Memory versions do not reuse native Memory-conditioned KV.
- Publish invalidates/reset native state before exposing new version.
- Commit with cached prefix is rejected.
- Query with retained KV validates exact acknowledged prefix.
- future Memory-aware cache identity includes model, strategy/state identity and version/fingerprint.
- Commit prefix reuse is rejected without a matching Memory checkpoint.

## 9. Recovery tests

- Worker crashes before Forward.
- Worker crashes during Forward.
- Worker crashes after Forward but before response.
- Worker crashes after receipt APPLIED but before client acknowledgement.
- Publish command acknowledgement is lost.
- native KV reset fails.
- repeated recover is idempotent.
- stale epoch cannot mutate a recreated session.

## 10. Performance gates

Compare against the pinned MemT baseline:
- Query latency and throughput.
- Commit latency and throughput.
- memory footprint per session.
- batch-size scaling.
- eager versus CUDA Graph.
- overhead from strategy dispatch.
- overhead from Request context metadata.

No performance claim is accepted without measurements on the same model, hardware, sequence lengths, batch sizes and feature flags.
