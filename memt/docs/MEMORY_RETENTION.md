# Session Memory Retention: design template and integration plan

This document is the template the implementation follows. Every retention
decision — native KV today, latent memory today, mamba/GDN state next — is
expressed as one placement choice over the same measured costs, under one
protocol contract. The code lives in `memt_stack.inference/`; the benchmark lives in
`tools/experiments/p1_pressure.py`. For the contribution scope and what this
repository does not claim, see [Design and contribution scope](docs/POSITIONING.md).

## 1. Problem

Agent sessions are long-lived, numerous, and capacity-bound. Three options exist
for a session that cannot stay resident:

1. recompute the prefix from tokens (O(context), queues behind other sessions);
2. offload native KV to host and restore it (O(context) bytes, exact);
3. restore a latent memory snapshot (O(1), exact for committed state).

A fixed token threshold cannot choose between them: the same 24k prefix is a
cheap recompute on one rank and dominant on another, and the choice also depends
on whether the session published memory and on how soon it will return.

## 2. Template: one placement decision

`runtime/placement.py` defines the shared decision surface:

| placement | meaning |
| --- | --- |
| `RESIDENT` | keep the state on device |
| `EXACT_RESTORE` | an O(1) exact copy exists (MemT memory snapshot) |
| `OFFLOAD` | copy to host now, restore exactly later (native KV) |
| `RECOMPUTE` | drop it and rebuild from acknowledged tokens |

A component reports a `Cost(capture_ms_per_token, restore_ms_per_token,
recompute_ms_per_token, exact_restore_ms)` and the template compares the
expected offload cost `capture + p * restore` against `p * recompute`, with a
veto factor for replay queueing that a per-token sample cannot see. A hard token
cap, when configured, remains an upper bound; it is never the decision rule.

Current components:

| component | exact restore | offload | decision owner |
| --- | --- | --- | --- |
| latent memory | yes (`has_memory`) | — | always wins when available |
| native KV (dense) | — | yes | `runtime/policy.py` |
| native KV (GDN hybrid) | memory only | unsupported | capture miss marks a drop |
| mamba/GDN state | memory-only today | next | same `Cost` contract |

Adding a component means implementing capture/restore/release plus `cost()`;
the eviction and create paths already loop over the same contract.

## 3. Protocol contract

- A session has one owner at a time. Leases fence requests; every finished
  request is fenced before the next turn.
- A retained-KV query either resends the acknowledged prefix or sends only new
  tokens plus `memt_append {context_len, prefix_hash}` (BLAKE2b-128 rolling
  digest). The service rejects a mismatch and the client falls back to a full
  replay once.
- A create/restore/reopen empties the native session, so its first query must
  carry or reconstruct the full prefix.
- An eviction that drops KV returns `retain_kv: false`, `degraded: true`. If
  `has_memory` is true the client continues in memory mode with new tokens
  only; otherwise it replays the full history. This is explicit, not inferred.
- `release_kv` downgrades a retained session to memory without closing it.
- Acknowledged prefixes are durable per session (`continuation/`); a KV skip is
  durable per session (`<id>.dropped`), so a restart degrades correctly instead
  of expecting a prefix whose KV was never written.

Invariants: no silent contract change; exact-restore output equals the
reference execution; delta output equals the legacy full-history KV path; a
dropped-KV replay equals stateless generation.

## 4. Online policy

- Inputs: measured `forward.prefill_ms/tokens`, `kv.capture_ms/tokens`,
  `restore.kv_ms/tokens`, and the session's idle time.
- Reuse probability is `exp(-idle / MEMT_KV_REUSE_HORIZON_MS)`.
- Capture is paid on every eviction; restore and recompute only if the session
  returns.
- `MEMT_KV_RESTORE_VETO` (default 2.0) keeps KV while a restore is at most this
  multiple of the recompute it replaces; `MEMT_KV_COST_MARGIN` damps noise.
- Until both a forward and a restore are measured, the policy captures, which
  preserves the pre-policy behaviour on a cold server.
- `MEMT_KV_RETAIN_MAX_TOKENS` is a hard bound, not the default rule.
- `max_sessions_per_rank=0` auto-sizes the resident set from the KV budget and
  `MEMT_SESSION_CONTEXT_TOKENS` at pool allocation, so a deployment does not
  throttle throughput with an arbitrary small session count.

### 4.1 Host KV tier

An evicted KV copy is staged in host memory (`MEMT_HOST_KV_SESSIONS`, default
64; `MEMT_HOST_KV_BYTES`, default 8 GiB) and serves the next create without a
disk read. KV disk writes go to a writer thread separate from memory snapshots,
so a create waits only for its small memory snapshot instead of an unrelated
O(context) KV fsync. Disk remains the cold/durable tier. Spill is incremental:
the host copy keeps the old prefix and an eviction captures only rows appended
since that copy (`kv.capture_incremental`), so a repeated eviction of a growing
session moves ~2 MB instead of ~300 MB.

At two resident slots and 24k context, deferring the write off the scheduler
thread took the pressure workload from 1.10 to ~4.1 turns/s and removed the
512 ms eviction stall from the steady p95 of a clean run (now 121-149 ms; a
co-scheduled GPU job can still produce 500-650 ms tails). That gain is the
eviction path, not a restore: those sweeps rarely re-create an evicted session,
so the host copy is written but not read back. Restore is a separate path and
runs when an evicted session returns. A focused 24k check
(`create -> one turn -> evict -> create`) restores memory and KV in 199 ms (the
~300 MB host-to-device copy), the next delta turn takes 124 ms, and its output
is byte-identical to a stateless full-history prefill. Section 6 therefore
separates capture/eviction pressure from restore benefit.

### 4.2 Lazy query registration

A query's rid already names its session and operation, so the service no longer
sends a `prepare` control message per turn. The scheduler registers the rid on
its first forward (`WorkerSessions.prepare_query`), which also refreshes the
session's recency and retires the previous record. A KV query needs no
completion message either: the worker marks it started when it enters a forward,
and treats it as non-owning once the native request is no longer inflight.
`has_active_request` consults that lifecycle, so eviction is not blocked by a
query whose reply already left. A record registered but not yet scheduled still
blocks, which keeps eviction from stealing a session with a queued request.
Memory-only sessions have no native request to observe and keep the explicit
`complete` notification (the control handler fast-paths it: no forward-stream
synchronize, no TP gather). A lost message is harmless: the next query's lazy
registration fences the same records, and release fences them again.

This changes only where registration happens, not what a forward sees: the
worker still prepares the record before `handle_generate_request` runs, so the
query path, KV continuation and memory layers are unchanged.
`MEMT_LAZY_PREPARE=0` restores the explicit prepare/fence path, which is useful
for an A/B measurement of the round trip.

## 5. Benchmark methodology

`p1_pressure` is the reference harness. It reports:

- cold first turn separately from steady-state turns;
- steady turns split into resident and spilled;
- a settled bucket after a first-turn checkpoint wave;
- goodput at an interactive SLO (default 500 ms);
- `native` (stateless) and `hicache` (vanilla SGLang hierarchical cache) as
  external baselines;
- shuffled arm order, per-arm server, and repeats whose token content differs,
  so a later repeat cannot inherit a warm radix cache (identical prompts made
  HiCache look like 60+ turns/s on its second repeat);
- `--interleave`, which restarts the server per group per repeat and shuffles
  group order, so a noisy shared host cannot favour whichever group ran in the
  quiet half of the window.

`--capacity` is the session working set for a no-eviction deployment; a small
value forces capacity pressure. Use at least six turns for short-context
comparisons; three turns over-weight the cold first request. With `--commit`,
each session is checkpointed once and reuses memory afterwards;
`--commit-every` stresses the commit protocol instead.

## 6. Single-GPU evidence (Qwen2-0.5B, 1 seed)

Steady-state p50/p95 and SLO-500 goodput. "no eviction" is `--capacity 0`
(auto-sized resident set); "pressure" pins capacity 2. Ranges cover two repeats
with distinct prompt content. The host also runs an unrelated GPU training job,
so absolute throughput drifts between runs; p50/p95 from the same window is the
stable signal.

| configuration | MemT | HiCache | result |
| --- | --- | --- | --- |
| 24k, 16 sessions, pressure 2 | adaptive 66-86 / 94-123 ms, 3.94-4.79/s, goodput 2.63-3.19/s | 295-301 / 330-369 ms, 3.37-3.38/s, goodput 2.25/s | p50 3.4-4.6x, p95 2.7-3.9x, throughput and goodput 1.17-1.42x |
| 24k, 16 sessions, pressure 2, fixed KV | 84-87 / 137-146 ms, 3.88-3.97/s, goodput 2.59-2.64/s | same as above | p50 3.4-3.5x, p95 2.3-2.7x, throughput 1.15-1.18x |
| 24k, 32 sessions, pressure 2, committed memory-only | 51-57 / 370-371 ms, 5.9-6.0/s, goodput 4.7-4.8/s | 397-409 / 439-492 ms, 8.9/s, goodput 6.9-7.0/s | p50 7.0-8.0x, p95 1.3x lower, goodput 0.68x |
| 24k, 32 sessions, pressure 2, fixed KV | 62-172 / 331-367 ms, 5.3-5.6/s, goodput 3.6-3.7/s | same as above | p50 2.3-7.7x lower; p95 under the 500 ms SLO in both repeats (HiCache crosses it in one); goodput mixed |
| 8k, 32 sessions, pressure 2, fixed KV | 57-59 / 65-173 ms, 11.2-11.9/s, goodput 7.5-8.0/s | 267-273 / 319-345 ms, 21.2/s, goodput 14.1/s | p50 4.6x, p95 1.9-4.9x lower, goodput 0.53-0.55x |
| 8k, 8 sessions, no eviction, 6 turns, interleaved | 113-119 / 126-178 ms, 28.0-29.9/s, goodput 23.3-24.9/s | 100-108 / 140-159 ms, 19.1-19.7/s, goodput 15.9-16.4/s | p50 1.05-1.19x higher, p95 parity, throughput 1.42-1.56x |
| 24k, 16 sessions, no eviction | 264-289 / 272-330 ms, 6.18-6.24/s, goodput 4.12-4.16/s | 230-314 / 352-418 ms, 3.37-4.67/s, goodput 2.25-3.12/s | p50 parity, p95 0.65-0.94x, throughput 1.32-1.85x |
| 8k, 16 sessions, no eviction | 109-176 / 119-204 ms, 24.4-28.9/s, goodput 16.2-19.2/s | 157-173 / 191-257 ms, 12.8-17.1/s, goodput 8.5-11.4/s | p50 mixed, p95 parity or better, throughput 1.43-2.25x |
| 24k, 8 sessions, no eviction, 3 turns | 106 / 140 ms, 6.74/s | 128 / 174 ms, 4.65/s | p50 1.2x, p95 1.24x, throughput 1.45x |
| 24k focused restore: create, one turn, evict, create | create 199 ms, next delta turn 124 ms | n/a | restores memory+KV; output identical to a stateless full-history prefill |
| hybrid GDN 24k, 4 sessions, committed, settled | 107 / 107 ms, 3.9x fewer tokens | native 1742 / 1766 ms | 16x lower p50; KV copy unsupported |

The pressure row is the headline the design targets: with two resident slots and
16 sessions, a steady turn returns in 66-86 ms at p50 instead of 295-301 ms,
and the run still completes more turns per second because the delta continuation
removes the per-turn context transfer and the eviction write moved off the reply
path. The 8k no-eviction row is the short-context case: p50 is 1.05-1.19x
higher, p95 is at parity, and throughput is 1.42-1.56x higher. Earlier
sequential runs reported a 1.4-1.6x p50 gap; interleaved measurement shows most
of that was host-load drift.

Without eviction at 16 sessions the two arms trade latency for throughput: MemT
p50 is parity at 24k and mixed at 8k, while throughput is 1.3-2.2x higher and
p95 is at parity or better. That is the operating point where HiCache's
batch-friendly stateless prefill is strongest.

At 32 sessions over two resident slots the operating envelope splits by metric.
At 24k the committed memory-only arm holds p50 at 51-57 ms and p95 at
370-371 ms, under the 500 ms SLO, while HiCache's p95 reaches 439-492 ms and
crosses the SLO in one repeat; fixed KV also stays under the SLO (331-367 ms).
Goodput, however, favours HiCache once over-subscription doubles (1.5x at 24k,
~2.6x at 8k): its stateless batched prefill absorbs 32 concurrent sessions,
while a two-slot MemT deployment serialises creates instead of batching
prefills. The 8k committed run also hit an admission limit: 3/148 and 7/132
creates returned an explicit 429 `capacity exhausted` after the client's ~10 s
retry window, so its p50/p95 describe the admitted turns only. This is client
retry and admission behaviour, not silent degradation: `degraded` is 0 in every
row. The capacity claim therefore stays a latency/SLO claim at long context,
not a throughput claim at every concurrency.

Both memory-only rows measure **cost, not answer quality**. Memory quality is
MemT-1.0's result (arXiv:2610.26825); this repository evaluates the serving path
around it. The bundled adapted checkpoints ship an untrained (near-zero) memory
block, so local runs exercise the mechanism but cannot reproduce the inherited
quality: `tools/experiments/e4b_recall.py` reports memory-only 0/3 against KV
3/3 on those shells. Quality numbers require official or trained weights.

`cost_probe` on the local shell quantifies the inversion: the memory state is
0.44 MB regardless of context, KV is 24 MB at 2k and 96 MB at 8k, memory restore
is ~2.7 ms against KV restore 19 ms and 64 ms. Fitted with
`tools/experiments/policy_model.py` at a 0.5 return probability, the KV/memory
crossover is ~2.1k tokens (see `docs/COST_MODEL.md`).

### 6.1 Accepted trade-offs

The short-context and high-concurrency rows are closed as accepted, not as open
tuning work:

- 8k, 8 sessions (no eviction): p50 is 113-119 ms against 100-108 ms
  (1.05-1.19x across the two repeats), p95 is at parity and throughput is
  1.42-1.56x higher. The deficit is not a stable >=5% regression, and the only
  scheduler lever measured (wave merging / `--schedule-conservativeness`) had
  no reproducible effect (section 9). MemT therefore does not trade latency for
  batching here, and no scheduler-side change is made.
- 16 sessions, no eviction (24k and 8k): p50 is parity or mixed, p95 is at
  parity or better and throughput is 1.3-2.2x higher. This is a throughput
  operating point, not a latency win: HiCache's stateless prefill batches
  better exactly when the working set is resident. No capacity or policy
  parameter is retuned to chase p50.
- 32 sessions, pressure 2: latency and SLO compliance favour MemT (p50 2.3-8.0x
  lower; p95 under 500 ms at 24k while HiCache crosses it in one repeat), but
  goodput favours HiCache (0.53-0.67x for MemT). Two resident slots serialise
  32 concurrent creates, and a stateless baseline has no such admission point.
  Reported as the boundary of the capacity claim rather than retuned: raising
  the slot count is a deployment choice and is the next experiment (capacity
  sweep), not a flag to tune in this row.

Reopen only if a multi-seed interleaved run shows a stable p50 deficit beyond
these ranges *and* a scheduler change is measured to pay for itself; neither
holds today.

A capacity-pressure sweep exercises capture, not restore: its sessions usually
do not come back before the run ends. The focused row covers the other half of
the contract, and shows a restored session continues with a delta turn instead
of re-prefilling 24k tokens.

Correctness: `delta == legacy full-history KV` exactly (all tested lengths);
`degraded replay == stateless` exactly; a restored 24k session's delta output is
identical to a stateless full-history prefill in the focused check. KV
continuation versus stateless prefill can differ by a token in other shapes
because the kernels run different batch sizes; that is a numerical property of
reusing KV, not of the delta protocol.

## 7. Integration path

- Add the placement decision and the component contract (`placement.py`,
  `policy.py`) as the only policy surface; keep the storage backends unchanged.
- Keep the control transport: correlated `GetInternalStateReq` RIDs, no new
  pickle socket.
- Ship the protocol additions (`memt_append`, `release_kv`, `degraded`,
  `has_memory`-dependent client mode) with capability advertisement in
  `capabilities()`.
- Defaults: `MEMT_KV_POLICY=cost`, veto 2.0, no hard cap; a deployment can pin
  `fixed` plus a cap for A/B comparison.
- Tests: `tests/test_continuation.py` and `tests/test_session_kv.py` cover the
  digest, sidecar, restart marker, placement and cap paths.
  `tools/experiments/verify.py` exercises them end to end against a live
  server: a published memory snapshot must restore after a real worker restart
  and reproduce its continuation, and a KV skip marker must survive in
  `<state>/kv/rank-<r>/<session>.dropped` and downgrade the restored session.
  `--no-lazy-prepare` runs the same checks on the fallback path.

## 8. Reproduce

```bash
cd MemT-1.0/inference

# capacity pressure: the headline comparison
PYTHONPATH=$PWD python -m tools.experiments.p1_pressure \
  --arms kv,adaptive,hicache --contexts 24576 --loads 16 --capacity 2 \
  --steps 3 --repeats 2 --seed 42 --kv-retain-max-tokens 0

# no eviction, six turns (short-context), interleaved A/B
PYTHONPATH=$PWD python -m tools.experiments.p1_pressure \
  --arms kv,hicache --contexts 8192 --loads 8 --capacity 0 \
  --steps 6 --repeats 2 --seed 42 --interleave --kv-retain-max-tokens 0

# committed agent pattern: checkpoint once, reuse memory afterwards
PYTHONPATH=$PWD python -m tools.experiments.p1_pressure \
  --arms memory,adaptive --contexts 8192,24576 --loads 8 --capacity 8 \
  --commits 2 --steps 5 --commit --kv-retain-max-tokens 0

# end-to-end contract checks: delta, KV restore, memory-only, commit/publish,
# memory snapshot and KV-skip marker across worker restarts
PYTHONPATH=$PWD python -m tools.experiments.verify --context 2048

# same contract on the explicit prepare/fence fallback path
PYTHONPATH=$PWD python -m tools.experiments.verify --context 2048 --no-lazy-prepare
```

## 9. Known limits

- Short-context comparisons need at least six turns: a three-turn window is
  dominated by the cold first turn and by HiCache's cache-warm variance. With
  interleaved six-turn runs (8k, 8 sessions) p50 is 1.05-1.19x higher, p95 is at
  parity and throughput is 1.42-1.56x higher. This is the one metric where MemT
  is not ahead; section 6.1 accepts it instead of trading latency for batching.
  Measured decomposition: disabling the memory read moves p50 by ~4%, decode
  overlap changes nothing (and conflicts with breakable graphs), multi-step
  decode (4) does not improve p50 or throughput, and breakable CUDA graphs save
  ~11%.
  `--schedule-conservativeness` in alternating blocks (3.0/0.3/3.0/0.3) showed
  no reproducible effect (117.2 vs 117.6, then 127.5 vs 88.0), so the earlier
  monotonic trend was host drift. A steady eight-session wave still splits into
  two to three prefill steps (`forward.prefill_requests` reports 1-2 for steady
  waves); that is the remaining measured lever, but no existing knob controls
  it.
- High concurrency without eviction (16 sessions, auto capacity) is a
  throughput win, not a latency win: p50 is parity at 24k and mixed at 8k, p95
  is at parity or better, and throughput is 1.3-2.2x higher. Do not claim a p50
  win at that operating point.
- 32 sessions pinned to two slots is admission-bound: the uncommitted replay arm
  fails 2-5% of creates with an explicit 429 `capacity exhausted` (the client
  retries for ~10 s, then gives up), and at 24k it drops to ~0.06 goodput
  because every evicted session must re-prefill its whole context. The committed
  memory-only arm survives the same load at 8k except for 3/148 and 7/132
  creates. Thirty-two simultaneous cold starts are not a realistic arrival
  pattern, but the retry window is a client parameter, and a longer window only
  trades explicit 429s for multi-minute create stalls. A ramp or admission queue
  is the real fix and is not implemented.
- Sequential group measurement on a noisy host overstates MemT/HiCache gaps;
  use `--interleave` so each arm sees the same load window.
- Capacity-pressure sweeps exercise capture, not restore: an evicted session
  usually does not return before the run ends. The focused
  create/evict/create check covers restore and continuation.
- Absolute throughput on this host moves with a co-scheduled training job; use
  same-window p50/p95 and repeat ranges rather than single absolute numbers.
- Hybrid GDN stores memory only; KV capture is unsupported and now marks the
  session so a restore degrades instead of expecting a prefix.
- TP > 1 is untested here (one GPU available); the KV file backend is per rank.
- LMCache is not integrated; HiCache is the external baseline. HiCache's own
  short-context numbers vary widely with batch warmup, so it is reported as a
  range rather than a single point.
- Multi-seed sweeps were not run; numbers above are one seed, two repeats where
  noted.
