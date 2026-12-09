# Session-memory cost model

The placement decision for a session that is about to be evicted is a cost
comparison. This document fixes the model, the parameters, and how each
parameter is measured. It is the analytical backing for H2 (the retention
inversion) and for the policy defaults in `runtime/policy.py`.

## Terms

For one session, at context length `L`:

| symbol | meaning | source |
| --- | --- | --- |
| `p` | probability the session returns within the retention horizon | trace / workload; `--return-prob` |
| `cp` | prefill cost per token (the recompute path) | `cost_probe` prefill slope |
| `kw`, `kr` | KV capture and restore cost per token | `cost_probe` slopes |
| `mw`, `mr` | memory capture and restore cost, constant in `L` | `cost_probe` means |
| `bk`, `bm` | KV bytes per token and memory bytes | `cost_probe` state sizes |

The model prices the expected cost of a session at the moment it is evicted,
including the case where it comes back:

```
recompute:    C_r = p * cp * L
keep KV:      C_k = kw * L + p * kr * L
keep memory:  C_m = mw + p * mr
```

`C_k` and `C_m` include the write at eviction; `C_r` has no write and pays the
full prefill on return.

## Thresholds

KV beats memory only while

```
L* = (mw + p * mr) / (kw + p * kr)
```

so KV is a short-context, high-return-probability choice; for long sessions the
O(L) write and restore dominate and memory wins. Memory beats recompute above

```
Lm = (mw + p * mr) / (p * cp)
```

and KV beats recompute only when `kw + p * kr < p * cp`, independent of `L`.

This is the inversion: the naive rule "keep KV when the session may return"
fails for long contexts, which is exactly the regime agent sessions live in.

## Measuring

```bash
MEMT_MODEL_ROOT=/models PYTHONPATH=$PWD \
  python -m tools.experiments.cost_probe --contexts 2048,8192,24576
python -m tools.experiments.policy_model \
  --probe tools/experiments/results/cost-probe-*.json --return-prob 0.5
```

`cost_probe` times full prefill, KV capture/restore, memory capture/restore and
reads the per-session footprint from the evicted files. `policy_model` fits the
per-token slopes and prints the thresholds and the winning arm at each context.
Do not reuse parameters from another machine: PCIe/NVLink, host memory and
storage bandwidth move `kw`, `kr` and `mw` by an order of magnitude.

## What P1 already shows

P1 groups A-D measure prefill and steady-state latency across contexts but do
not isolate capture/restore, so they cannot fit `kw`/`kr`. They do show the
shape the model predicts: at 24k under pressure the memory-bearing arms hold
~66-91 ms steady turns where HiCache is at ~230-370 ms, and at 8k resident the
gap closes (buffer effects dominate). The probe is what turns that shape into a
predictive threshold.

## Assumptions and limits

- Expected-cost comparison, not a queueing model: it ignores transient
  contention from many simultaneous captures. `cost_probe` runs one session at
  a time; the capacity experiments cover concurrency.
- `p` is exogenous. Use the measured return-time distribution from the trace;
  the threshold is a function of it, and the sensitivity to `p` is part of E3.
- Memory quality is inherited from MemT-1.0 (arXiv:2610.26825). The model prices
  the serving path only; H4 checks that restore preserves the inherited quality.
- Capture timing may include asynchronous enqueue rather than the full write.
  The restore path (create) is what the returning session pays, and that is
  timed directly.
