# Design and contribution scope

This document fixes *what this repository claims* and *what it does not*. It is
the reference for the paper and for the public release: every later change
should either strengthen one of the claims below or stay out of scope.

## Thesis

This repository is the **memory management layer** for MemT-style session
memory inside SGLang. The memory representation and its quality come from
MemT-1.0 (arXiv:2610.26825); what this work builds is the manager around it:
where a session's memory lives, when it is captured or dropped, how it is
restored, and what the client must resend when it is not.

The unit of management is the session, not the request. Like a page manager for
latent memory, the layer owns admission, placement, eviction, write-back,
restore, retention and a fault contract (explicit degradation). Existing serving
systems manage request/prefix caches; agent sessions need durable, mutable,
bounded memory that survives eviction and restart without changing meaning.

## Inherited result

The memory model itself is MemT-1.0's contribution, not this repository's: a
persistent state of constant size, trained memory quality, and the ~66x storage
reduction at 128K history are established by the MemT tech report
(arXiv:2610.26825). We take that result as given. What is new here is the
memory management layer that turns such a memory into a schedulable, durable,
evictable resource; the memory block is an input to this work, not a claim of
it.

## The mismatch with current systems

1. **Unit.** Prefix/KV caches (HiCache, vLLM APC, LMCache, Mooncake) key on
   token prefixes and treat entries as immutable and disposable. An agent
   session is mutable, owned by one client at a time, and its state is part of
   the answer, not an optimisation: losing it is a correctness failure, not a
   slow path.
2. **Cost.** Offloading native KV costs O(context) bytes to move and restore, so
   capacity elasticity degrades exactly when contexts get long. Elastic session
   capacity requires a state whose size does not grow with the conversation.
3. **Layer.** Application memory frameworks (MemGPT-style paging, retrieval or
   summarisation memories) sit above serving and have no capacity, SLO or
   durability contract. Serving systems sit below them and have no notion of
   committed session state. The layer in between is empty.

## Contributions

**C1. A placement abstraction for heterogeneous session memory.**
A session can hold native KV, a latent memory state, or only the acknowledged
tokens. Evicting it is one decision over
`RESIDENT / EXACT_RESTORE / OFFLOAD / RECOMPUTE`, with a component reporting
measured per-token costs and an expected return probability
(`memt_stack.inference/runtime/placement.py`). The decision surface is shared by all
memory kinds; storage backends stay behind it.

**C2. A retention policy whose default inverts the obvious rule.**
Under capacity pressure, keeping KV for a memory that was already evicted is a
net loss: the restore is O(context) and the session may not return. The policy
therefore persists memory-only for spilled sessions and keeps KV for resident
or short-context ones (`runtime/policy.py`). The rule is derived from measured
capture/restore/prefill costs and reuse probability, not from a token
threshold. This is a design finding, not a tuning trick: it defines where KV
retention is worth its cost.

**C3. A restore protocol that makes eviction and restart semantically safe.**
Committed boundaries, digest-checked delta continuation, an explicit
`degraded` answer when KV was dropped, and durable per-session skip markers
across process restarts (`runtime/control.py`, `runtime/session_kv.py`). The
client always knows whether it must resend a prefix or may send only new
tokens. Cache-style best effort is not enough once memory is part of the answer.

**C4. A write-back substrate for O(1) memory snapshots.**
Latent memory is captured with one device-to-host copy, staged in host memory,
written asynchronously, and restored locally before falling back to the shared
file (`runtime/snapshots.py`, `runtime/session_kv.py`). Snapshot and KV writes
are separated so a create waits for the small memory snapshot, not an unrelated
O(context) KV fsync. Per-rank storage backends (`file`, `gmmr`) and bounded
retention keep the directory finite.

**C5. Managing a MemT-style memory, not redefining it.**
The memory block is inherited from MemT-1.0; `docs/ADAPTED_CHECKPOINTS.md`
documents the adaptation format. The serving contract does not depend on a
particular backbone: the same placement, protocol and storage paths drive a
stock KV session and a latent-state session. The contribution is the resource
abstraction; the memory model's quality is MemT's result.

## What this is not

- Not a claim about the memory model. Bounded-state quality and the ~66x storage
  result belong to MemT-1.0 (arXiv:2610.26825); this repository evaluates serving
  behaviour around that state.
- Not a new attention kernel, KV compression scheme, or scheduler for a single
  sequence.
- Not "faster than HiCache on every workload". In the resident short-context
  case p50 is slightly worse; at 16 resident sessions it is parity or mixed.
  Those rows define the operating envelope, they are not hidden.
- Not a replacement for prefix caching. Residency still benefits from it; the
  claims are about what happens when the working set does not fit.

## Positioning

| line of work | unit | semantics | what it does not provide |
| --- | --- | --- | --- |
| prefix/KV cache (HiCache, APC) | token prefix | best-effort, immutable | session ownership, commits, durable state |
| KV store/offload (LMCache, Mooncake) | block/prefix pool | best-effort transfer | O(1) state, eviction/restore contract |
| instance migration (ServerlessLLM-style) | engine instance | checkpoint/restore | per-session placement at turn granularity |
| agent memory (MemGPT-style) | application records | lossy retrieval | capacity, SLO, serving integration |
| recurrent/compressed state (Mamba/GDN, KV compression) | model internals | fixed or reduced state | multi-tenant capacity policy, protocol |
| **this work** | **session** | **durable, mutable, bounded memory** | — |

## Claims and evidence

| claim | experiment | asset | stage | status |
| --- | --- | --- | --- | --- |
| H1 capacity elasticity: at fixed GPU memory and a p95 SLO, more sessions fit when per-session state is O(1) instead of KV-sized | `p1_pressure` (memory / kv / adaptive / native / hicache; 8k and 24k; 8 and 16 sessions) | adapted shell | local | single-GPU evidence, 1 seed x 2 repeats |
| H2 inversion: KV retention for spilled sessions is not net-positive | `p1_pressure` arms plus the measured cost model | adapted shell | local | measured; policy default; model in `docs/COST_MODEL.md` |
| H3 protocol safety: eviction and restart cannot change an answer silently | `verify` (delta, KV restore, memory-only replay, commit/publish, restart markers) | adapted shell | local | implemented, 6/6 in both modes |
| H4 serving fidelity: eviction, restore and chunking do not degrade the inherited memory quality | `e4b_recall` on trained weights, plus `verify` round trips | official / trained | server | harness ready; local shells cannot exercise it |

Two tracks, because they need different assets:

- **Local (mechanism).** Correctness, protocol, placement cost and capacity on
  the adapted shells. No quality claim is made here.
- **Server (quality and scale).** The inherited memory quality is measured only
  on official or trained weights, after the local track passes. The bundled
  adaptations initialize the memory block to (near) zero
  (`f_down` is exactly zero, `g_down` std 1e-3), so their memory row is a
  context-free model; local runs exercise the serving mechanism only.

The capacity and inversion claims do not depend on the memory model's quality:
they compare representations and placement costs. H4 is the claim that the
serving path preserves whatever quality MemT-1.0 establishes.

The paper-level contract — headline, contributions, evaluation matrix and kill
criteria — is in [Paper story and contract](PAPER_STORY.md).

## Operating envelope

- **Strong:** long context, sessions greater than resident slots, capacity
  pressure, session returns within the reuse horizon. p50 and tail both drop
  because the turn no longer replays the context.
- **Neutral:** resident short-context sessions (8k), where HiCache's stateless
  batch prefill is competitive; throughput still favours this work.
- **Weak:** one-shot requests with no session identity; nothing here applies.

## What would falsify the thesis

- The inherited memory quality does not survive the serving path — a state that
  is correct inside the model but degraded by chunking, commit boundaries or
  restore. Then the placement abstraction still holds, but its main enabler
  needs fixing first.
- KV offload becomes cheap enough at scale (very fast interconnect, large host
  tiers) that O(1) state stops mattering; then the placement abstraction still
  holds but its payoff shrinks.
- Real agent traces are dominated by short, disposable sessions; then prefix
  caching is sufficient.

## Roadmap

1. **Positioning (this document).** Freeze the claims; make docs and code say the
   same thing.
2. **Serving fidelity.** Show that eviction, restore and chunking preserve the
   inherited quality (round-trip exactness plus recall on trained weights),
   rather than re-deriving the memory model.
3. **Scale.** At least a 7B-class backbone, tensor parallelism, 100+ sessions,
   real agent traces.
4. **Baselines.** LMCache, Mooncake, vLLM APC, HiCache, stateless.
5. **Artifact.** Public repository, adapted-checkpoint path or weights, CI
   (`ruff`, unit tests, `verify`), one-command reproduction.
6. **Paper.** Systems framing (MLSys/OSDI-class): abstraction, policy,
   protocol, substrate; evaluation follows the claims above.

## Code map

| concept | module |
| --- | --- |
| placement decision | `memt_stack.inference/runtime/placement.py` |
| online retention policy | `memt_stack.inference/runtime/policy.py` |
| session/KV capture and restore | `memt_stack.inference/runtime/session_kv.py` |
| snapshots, staging, async writes | `memt_stack.inference/runtime/snapshots.py` |
| control plane and degradation | `memt_stack.inference/runtime/control.py` |
| worker session table | `memt_stack.inference/runtime/worker_sessions.py` |
| contract checks | `tools/experiments/verify.py` |
| capacity experiments | `tools/experiments/p1_pressure.py` |
