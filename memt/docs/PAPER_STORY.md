# Paper story and contract

Working title: **A Memory Manager for Stateful LLM Sessions** (no system name yet;
`MemServe` is taken by prior work, avoid it).

This is the contract every experiment is measured against. If a result does not
move one of the claims below, it does not go in the paper. If a kill criterion
fires, the headline changes before more engineering is spent.

## Thesis

LLM serving is request-centric; agent workloads are session-centric. The unit
that needs managing is **session memory**, and the right abstraction is a
**memory manager**, not a bigger cache: one layer that owns admission,
placement, eviction, write-back, restore, retention and a failure contract over
heterogeneous state (latent memory, native KV, acknowledged tokens, recompute).

The memory model itself is inherited: bounded, constant-size, trained memory is
MemT-1.0's result (arXiv:2610.26825). The paper's contribution is the manager
that makes such memory a schedulable, durable, multi-tenant resource.

## Headline

**A. Capacity decoupling.** At fixed GPU memory and a p95 SLO, a serving system
with a session-memory manager fits N times more concurrent sessions than
KV-centric serving, because per-session state no longer scales with context
length.

Supporting claims:

**B. Elasticity.** Eviction and restore are invisible: no re-prefill on the hot
path, bounded restore latency, and an explicit `degraded` answer when memory was
dropped. Capacity in A is not bought with silent correctness loss.

**C. SLO control (one section, not the headline).** Session memory is admission-
controlled and shared fairly across tenants; memory pressure turns into an
admission decision instead of a latency cliff.

## Contributions

1. **The abstraction and its cost model.** Session memory as a managed resource:
   state kinds, lifecycle, invariants, and placement formalised as minimising
   recompute plus transfer under SLO and memory constraints. *New versus prior
   work:* prior systems manage request prefixes or KV blocks; none manages
   mutable, owned, durable session state across representations.
2. **A retention policy with a derived inversion.** Keeping KV for a spilled
   session is net-negative once restore cost and return probability are priced;
   the threshold is derived, not tuned, and predicts where the inversion flips
   across hardware and backends. *New:* a serving-level design rule backed by a
   cost model, not a cache heuristic.
3. **A crash-consistent restore protocol.** Committed boundaries, digest-checked
   delta continuation, explicit degradation, durable skip markers; invariants
   checked by fault injection. *New:* cache-style best effort is replaced by a
   contract that makes eviction and restart semantically safe.
4. **An implementation and a capacity result.** SGLang integration without
   forking the scheduler, O(1) write-back with host staging, multiple storage
   backends, and the N-times-sessions result at 7B-class scale with tensor
   parallelism.

## Why not existing systems

| system | what it manages | why it does not solve this |
| --- | --- | --- |
| vLLM APC, SGLang HiCache | immutable token prefixes | no ownership, no commits, no durable session state |
| LMCache, Mooncake | KV blocks / pools | O(context) bytes, best-effort transfer, no restore contract |
| ServerlessLLM-style migration | engine instances | not per-session, not at turn granularity |
| Mamba/GDN serving | one sequence's recurrent state | no multi-tenant manager, no lifetime or admission |
| agent memory frameworks | application records | above serving; no capacity, SLO or durability |

## Evaluation matrix

`status` is where the evidence stands today. Everything marked server needs
official or trained weights; local shells exercise mechanism only.

| id | claim | experiment | arms / baselines | metrics | scale | status |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | A capacity | sessions at fixed p95 SLO, sweeping context and load | this work (adaptive), fixed-KV, fixed-memory, stateless, HiCache, LMCache, Mooncake, APC | sessions at SLO, sessions/GB, goodput | 7B+, TP, 100+ sessions, real traces | planned, server |
| E2 | B elasticity | evict/restore under steady turns | this work vs KV offload vs re-prefill | restore p50/p95, recompute tokens per turn, degraded rate | same as E1 | local partial (P1), server pending |
| E3 | policy | oracle gap and threshold sensitivity | adaptive vs fixed thresholds vs oracle | cost gap, predicted vs observed inversion point | 3 hardware/backend configs | model + local probe; crossover ~2.1k tokens at p=0.5; server verification pending |
| E4 | protocol | fault injection | kill -9, partial snapshot, stale marker, concurrent create/evict | invariant violations, silent-change rate | local | implemented (`verify` 6/6); injection pending |
| E5 | generality | two state kinds, two model families, third if available | latent + KV (+ recurrent) | same metrics as E1 | server | planned |
| E6 | overhead | resident short-context case | this work vs HiCache | p50/p95, throughput | local | measured (8k envelope) |

Reference estimate for E1, to be replaced by measurement: KV bytes per token is
`2 x layers x kv_heads x head_dim x dtype`; a latent memory state is constant in
context length. The capacity ratio is the ratio of the two at a given context,
minus what the policy actually keeps resident.

## Kill criteria

- **K1.** At 7B-class scale, capacity gain at the p95 SLO is below 2x: headline A
  is dead; pivot to B (elasticity) or C (SLO control).
- **K2.** The derived threshold mispredicts the inversion on more than one of
  three hardware/backend configurations: demote the policy from a contribution
  to an empirical observation.
- **K3.** The manager adds more than 5% p50 in the resident case with no
  throughput gain: revisit policy defaults before claiming an envelope.
- **K4.** With trained weights, serving degrades recall relative to resident KV:
  the memory path is not usable for correctness; pivot to KV/token
  representations and drop the latent path from the headline.
- **K5.** On real traces the manager does not beat fixed strategies: keep the
  abstraction and protocol, drop the policy claim.

## Threats and pre-emption

- **"This is MemT plus SGLang."** Show the manager with KV-only sessions and a
  second model family; the latent path is one state kind, not the system.
- **"This is a cache hierarchy."** Formalise the decision problem and report the
  oracle gap; caches do not have commits, ownership or a degraded contract.
- **"The inversion is hardware-specific."** Predict it from measured costs and
  show the prediction across configurations.
- **"Too small."** E1/E5 at 7B+, TP, 100+ sessions, real traces.
- **"Memory-only quality."** Not claimed. Quality is inherited; the serving
  claim is that restore preserves it (E4 + fidelity on trained weights).

## Dependencies

- Official or trained MemT weights on a >=7B backbone and a multi-GPU server.
  The smallest official model is 36B BF16 (~72 GB of weights); weight
  quantization is not supported by the runtime, so a 32 GB card cannot host it.
- Real agent traces (TraceLab coding trace is already wired into E8).
- LMCache / Mooncake / APC baselines on the same hardware.

## Milestones

1. **M0 contract** (this document): freeze headline, claims, evaluation table,
   kill criteria.
2. **M1 formal model.** Cost model, placement objective, derived inversion
   threshold; offline fit against P1 numbers.
3. **M2 capability.** E1/E2 on the server with official weights.
4. **M3 correctness.** Fault injection for E4; invariants documented.
5. **M4 breadth.** E5 generality and the external baselines.
6. **M5 artifact and writing.** Public repo, reproduction script, paper draft.

## Current assets

- Placement, retention policy, snapshots, protocol: `memt_stack.inference/runtime/`.
- Capacity and inversion evidence: `tools/experiments/p1_pressure.py` (P1
  groups A-D in `MEMORY_RETENTION.md`).
- Contract checks: `tools/experiments/verify.py` (6/6 in both modes).
- Serving-fidelity harness: `tools/experiments/e4b_recall.py` (needs trained
  weights; local shells are untrained).
- Positioning and boundaries: `docs/POSITIONING.md`.
