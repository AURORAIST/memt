# A Memory Manager for Stateful LLM Sessions

**Capacity-elastic serving for long-lived conversations on a fixed GPU budget.**

This repository contains the session memory management layer we built between an SGLang serving engine and its storage. It decides where a session's state lives, when it is written back, how it is restored, and what the client is promised when a state cannot be restored. The effect is to turn GPU memory from a constraint on *context length* into a constraint on *resident sessions*.

The memory representation itself, a bounded latent session state plus optional native KV, is inherited from MemT-1.0. This project does not re-define or re-train that memory. It makes the state schedulable, persistent, and safely shareable. See [Attribution](#attribution).

## The problem

Serving systems manage requests; applications manage conversations. The layer in between is missing, and three mismatches follow:

- **Unit mismatch.** Prefix and KV caches assume state is immutable, disposable and addressed by tokens. A session is mutable, owned, and its state is part of the answer: losing it is a correctness failure, not a slow path.
- **Cost mismatch.** Native KV grows with context. Placement, migration and restore therefore become most expensive exactly when capacity pressure is highest.
- **Layer gap.** Application-side memory frameworks expose no capacity, SLO or durability contract; serving engines have no notion of a session as a resource. Nothing owns the handoff.

## What this project contributes

1. **A placement abstraction.** One decision surface for every state representation: resident, exact restore, offload, recompute. Storage backends, model families and state kinds sit below it and can change without changing the policy.
2. **A retention policy with a negative result.** Keeping KV for a spilled session is not always worth it. Once write-back, restore and return probability are priced together, long-context sessions under capacity pressure are better served by keeping only the bounded memory state. The crossover is derived from measured costs rather than a fixed token threshold.
3. **A restore protocol.** State decisions happen only at committed boundaries. Continuations carry a prefix-consistency digest, so a restored session receives exactly the tokens it missed. When a state cannot be honored, the client is told explicitly; degradation is never silent, and it survives process restarts.
4. **An O(1) write-back substrate.** The small memory state is copied once and written asynchronously, while the O(context) KV write stays off the response path. Reads are local-first with a shared-store fallback and backfill, and retention is bounded.
5. **Lifecycle and admission.** The request carries its session identity, so registration, completion detection and eviction candidacy need no extra control round trips. Capacity pressure becomes an admission and placement decision instead of a latency cliff.

## Design at a glance

| Module | Question it answers | Contract |
| --- | --- | --- |
| Placement | What form should this session's state take right now? | Four paths, one cost interface |
| Retention | Is KV worth keeping for a spilled session? | Cost-aware, per-session, boundary-safe |
| Restore | How is semantic equivalence guaranteed after eviction or restart? | Commit boundary, digest-checked delta, explicit degradation |
| Write-back | How does persistence stay off the critical path? | O(1) snapshot, async write, local-first read |
| Lifecycle | When does a session exist, end, or become evictable? | Identity in the request, lazy registration, cost-aware candidacy |

The two control-plane modules (placement, retention) share one policy surface. The two data-plane modules (restore, write-back) guarantee that moving state neither changes the answer nor stalls it. A full design overview is in [inference/docs/DESIGN_zh.md](inference/docs/DESIGN_zh.md) (Chinese; an English version is in preparation).

## Repository layout

```
src/memt_stack/inference/        manager, launcher, client, model adapters
inference/patches/            three SGLang source patches and an applier
inference/tools/experiments/  E1-E8, capacity-pressure runs, contract verifier
inference/tests/              unit and protocol tests
inference/docs/               design, positioning, constraints, runbook, baselines
gmmr/                         optional local-mirror snapshot backend
```

The management layer is out-of-tree. SGLang needs code changes for exactly three capabilities (Flash memory decode graphs, stable top-k, strict numerics); those live as separately applied patches against a pinned SGLang 0.5.16 baseline. Nothing is monkey-patched at import time.

## Quick start

Requirements: Linux, NVIDIA CUDA, Python 3.11 or newer, an SGLang checkout when patched features are needed, and one GPU large enough for the chosen checkpoint. The adapted 0.5B shell runs on a single 24 GB card.

```bash
git clone -b memt-main https://github.com/AURORAIST/memt_stack.matrix_memory.git
cd gmmr
python -m venv .venv && . .venv/bin/activate
pip install -e 'inference[server]'

# Optional: inspect or apply the three SGLang patches
python inference/tools/apply_sglang_patch.py /path/to/sglang
python inference/tools/apply_sglang_patch.py /path/to/sglang --apply

export MEMT_MODEL_ROOT=/models
python -m memt_stack.inference.launch \
  --model-path "$MEMT_MODEL_ROOT/MemT-Qwen2-0.5B-Initial" \
  --port 30000
```

The HTTP contract, client usage and the full flag list are in [inference/README.md](inference/README.md). A single command exercises snapshots, delta continuation, restart recovery and the explicit prepare fallback:

```bash
cd inference
python -m tools.experiments.verify --model "$MEMT_MODEL_ROOT/MemT-Qwen2-0.5B-Initial"
```

Model weights are not distributed here. Checkpoint formats and how to assemble an adapted shell are documented in [inference/docs/ADAPTED_CHECKPOINTS.md](inference/docs/ADAPTED_CHECKPOINTS.md).

## Evidence on a single 32 GB GPU

All numbers below come from one consumer card shared with unrelated workloads. Read them as relative comparisons inside one measurement window, not as absolute performance.

**Real-trace serving, 16 sessions x 6 turns, forced eviction every turn, 32K window** (SGLang 0.5.16; LMCache 0.4.7):

| Arm | p50 | p95 | Max | Cached tokens |
| --- | --- | --- | --- | --- |
| Memory-only (this work) | 38.2 ms | 135.8 ms | 192.6 ms | 0 |
| Memory + KV | 60.4 ms | 178.5 ms | 6308.2 ms | 894,125 |
| HiCache | 55.5 ms | 259.9 ms | 296.9 ms | 894,205 |
| LMCache | 58.4 ms | 200.4 ms | 283.1 ms | 894,205 |

Memory-only sends only new tokens, so it has nothing to cache-hit; the baselines replay history and therefore report cached tokens. The advantage is in the tail and in the per-session footprint, not in the median.

**Capacity pressure, 24K context, 16 sessions, 2 resident slots:** steady-state p50 85-90 ms, p95 115-149 ms, 3.7-4.1 turns/s, with every spilled session restored from its bounded state.

**Known boundary.** With 32 concurrent sessions pinned to 2 resident slots, a stateless batch-prefill baseline can reach higher goodput (about 1.5x ours at 24K, 1.9x at 8K). The claim is therefore stated precisely: capacity-elastic latency and SLO under fixed memory, not throughput at arbitrary oversubscription.

**What is not measured here.** The memory-quality question cannot be answered on this card. The bundled adapted shells ship an untrained memory block, so their memory-only arm answers at chance (0.25 on a 4-way recall probe, against 1.00 for KV and replay); that is a failure-mode check, not a quality result. Official weights are 36B at BF16 (about 72 GB) and do not fit in 32 GB. Quality stratification and a capacity sweep at 7B scale are server-stage work.

## Status and scope

- Protocol and mechanism checks pass locally: 96 unit tests, plus an end-to-end verifier covering restart recovery, explicit degradation, and the non-lazy prepare fallback.
- Weights are not included; the memory model is not retrained here; quantization is not supported and is treated as a hard constraint, not a configuration option.
- Pending: official-weight quality evaluation, capacity sweep at 7B and above, multi-card TP, multi-seed repeats, and the Mooncake/LMCache baselines at scale.
- The project targets a systems venue. It does not claim to improve the memory model, to replace prefix caching, or to beat stateless batching on raw throughput.

## Documentation

| Document | Content |
| --- | --- |
| [Design overview](inference/docs/DESIGN_zh.md) | Modules, motivation, contracts, invariants (Chinese) |
| [Positioning](inference/docs/POSITIONING.md) | Claims, falsification criteria, venue fit |
| [Paper story](inference/docs/PAPER_STORY.md) | Narrative and evidence plan |
| [Cost model](inference/docs/COST_MODEL.md) | What the retention policy measures and predicts |
| [Integration constraints](inference/docs/INTEGRATION_CONSTRAINTS.md) | Supported deployments and hard limits |
| [Runbook](inference/docs/RUNBOOK.md) | Hardware choices, weight budget, operating procedure |
| [Baselines](inference/docs/BASELINES.md) | Real traces, HiCache, LMCache, Mooncake |
| [Memory retention](inference/MEMORY_RETENTION.md) | Retention policy and the full experiment matrix |
| [Inference package](inference/README.md) | HTTP contract, client, flags, checkpoint formats |

## Attribution

The bounded memory representation, the MemT-1.0 model family and all trained weights are the work of MemTensor and are described in *MemT-1.0: Towards Memory-Native Evolution* ([arXiv:2610.26825](https://arxiv.org/abs/2610.26825)). The memory-quality conclusions belong to that work. This repository contributes the serving-side management layer: placement, retention, restore contract, write-back and lifecycle, together with the experiments that evaluate them.

The E8 baseline uses a public coding-agent trace (TraceLab, CC BY 4.0). The trace is downloaded at run time and is not redistributed here. LMCache and Mooncake remain under their own licenses.

## License

The repository software is distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE); paper materials are under [CC BY-NC-SA 4.0](LICENSE-PAPER). Bundled third-party components retain their own licenses; see the component table in [inference/README.md](inference/README.md#licensing). Model weights, datasets and benchmark assets are not covered by these licenses and follow their own terms.

## Citation

If you use the memory model or its weights, cite the original work:

```bibtex
@article{memt2026,
  title   = {MemT-1.0: Towards Memory-Native Evolution},
  author  = {MemTensor},
  journal = {arXiv preprint arXiv:2610.26825},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.26825}
}
```

If you reference the management layer, cite this repository; a technical report is in preparation.
