# Experiment suite

The E1-E7 scripts measure session-state serving: capacity under eviction,
memory+KV restore versus re-prefill, ablation of the eviction/storage paths,
restore fidelity, crash recovery, per-session storage growth, and sensitivity
to load, think time and append length.

## Fixed publication matrix

The paper uses one main model and one appendix model. Do not compare numbers
produced by different models under the same `latest` name.

| Role | Checkpoint | Families | Experiments |
| --- | --- | --- | --- |
| Main | `MemT-Qwen2-0.5B-Initial` | `memt_qwen2` | E1-E7 |
| Appendix | `MemT-Qwen3.5-0.8B-Initial` | `memt_qwen3_5_dense` | E4, E6 |

E8 is the external baseline and real-trace experiment; run it separately because
it needs a local trace file:

```bash
python -m tools.experiments.run e8 \
  --model /models/MemT-Qwen2-0.5B-Initial \
  --base-model /models/Qwen2.5-0.5B-Instruct \
  --trace /data/syfi_coding_trace.jsonl.gz
```

The trace is the public TraceLab coding-agent trace (CC BY 4.0), available at
`https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz`.
E8 replays its round shape with per-turn eviction for MemT and compares against
a vanilla SGLang server with hierarchical KV cache on the same-size base model.
This is a serving-path comparison, not a model-quality comparison. Pass
`--execution legacy` to run MemT with its conservative eager defaults; the
default (`recommended`) enables the documented CUDA-graph configuration so the
comparison is not dominated by a serving-configuration mismatch.

P1 sweeps capacity pressure at long context and reports five arms: `memory`
(replay when nothing was committed), `kv` (always capture), `adaptive` (online
placement model), `native` (stateless full-history prefill), and `hicache`
(vanilla SGLang with hierarchical KV cache as the external baseline). It
separates the cold first turn from steady-state turns, and steady turns into
resident and spilled, because mixing them lets a handful of cold prefills
masquerade as KV overhead. Each arm's order is shuffled per repeat; the adaptive
arm and the HiCache baseline run on their own servers so the policy/backend is
the only difference.

```bash
python -m tools.experiments.p1_pressure \
  --arms memory,kv,adaptive,native,hicache \
  --contexts 8192,16384,24576 --loads 8,16 \
  --steps 3 --repeats 2 --seed 42 --kv-retain-max-tokens 0
```

Set `--capacity` to the session working set for a no-eviction deployment, or a
small value to force eviction pressure. With `--commit`, each session is
checkpointed once on its first turn and reuses memory afterwards (the intended
agent pattern); `--commit-every` checkpoints every turn and stresses the commit
protocol instead. `--commits` bounds concurrent commit forwards: a 24k prompt
committed by many sessions at once can exhaust the KV pool even when the
transaction slots are available.

## Matrix-memory resource ledger smoke

Run this from `memt/inference/` after installing the project in editable mode.
It uses a tiny deterministic matrix and does not need a model checkpoint:

```bash
python -m tools.experiments.resource_ledger_smoke \
  --output-dir tools/experiments/results/resource-ledger-smoke \
  --device cpu --pool-bytes 512
```

Use `--device cuda` to exercise the real CUDA residency path on a GPU host.
The runner writes `resource_events.jsonl` and `resource_summary.json`. The
summary keeps exact HBM / Host allocation lifetimes separate from sampled
three-tier occupancy; SSD pack extents are not double-counted as independent
physical allocations.

Generate a cost report from a saved ledger with:

```bash
python -m tools.experiments.resource_cost_report \
  --events tools/experiments/results/resource-ledger-smoke/resource_events.jsonl \
  --output tools/experiments/results/resource-ledger-smoke/cost_report.json
```

The report separates exact and sampled Byte·Second, peak managed bytes,
transfer volumes, transaction outcomes, and timing scopes. CUDA
`host_enqueue` is reported as host submission latency, never GPU execution
time.

## Same-budget matrix-memory baselines (U5.2.2)

The runner builds one deterministic tenant/page access trace and replays that
exact trace against five arms:

- `independent`: per-tenant reference caches with isolated equal shares;
- `fifo` / `lru`: shared reference cache models;
- `memt-existing`: the current fixed-preallocation `PagedStatePool`;
- `gmmr-managed`: the real matrix-memory `Runtime`, `DevicePool` and
  `PageResidencyManager`.

CPU smoke:

```bash
python -m tools.experiments.baseline_runner \
  --output-dir tools/experiments/results/u522-smoke \
  --device cpu --tenants 4 --pages-per-object 4 \
  --page-side 8 --pool-bytes 2048 --rounds 1
```

For a real 1 GiB CUDA pool, use a larger working set so the run actually
experiences pressure. This example creates four 512 MiB logical matrices and
replays their pages without constructing a full host-side matrix:

```bash
python -m tools.experiments.baseline_runner \
  --output-dir tools/experiments/results/u522-cuda-1g \
  --device cuda --tenants 4 --pages-per-object 2048 \
  --page-side 256 --pool-bytes 1073741824 \
  --host-bytes 268435456 --ssd-bytes 8589934592 --rounds 1
```

Each arm writes its own `resource_events.jsonl` and `cost_report.json`;
the top-level `baseline_summary.json` records the configuration, Git SHA,
environment, exact trace hash and arm outcomes. `access_trace.jsonl` is saved
so the same workload can be replayed later.

Important interpretation rules:

- Independent/FIFO/LRU are deterministic reference models. Their simulation
  latency is not comparable with the measured MemT or GMMR runtime latency.
- MemT's current `PagedStatePool` preallocates all session pages and has no
  eviction or Host/SSD spill in this baseline. If its allocation exceeds the
  shared budget, the result is explicitly `budget_exceeded`.
- GMMR runs through the actual Runtime and bounded DevicePool. `--device cpu`
  is a BytearrayDeviceBackend correctness smoke, not GPU evidence.
- This first trace measures read-only page residency. Transaction updates,
  Patch invalidation/rebuild and CUDA Timeline costs remain separate workloads.

## Fixed-budget HBM pressure sweep (U5.4)

Hold the managed DevicePool capacity constant while increasing the logical
matrix working set. Each point uses the actual matrix-memory Runtime,
DevicePool and PageResidencyManager; it is not a cache-policy-only simulation.

CPU correctness smoke with a two-page pool:

```bash
python -m tools.experiments.hbm_pressure \
  --output-dir tools/experiments/results/u54-pressure-cpu \
  --pool-bytes 512 --page-side 8 --ratios 0.5,1,2,4 \
  --rounds 3 --seed 7 --device cpu
```

CUDA run on the target GPU (example: fixed 1 GiB pool, 256x256 float32 pages):

```bash
python -m tools.experiments.hbm_pressure \
  --output-dir tools/experiments/results/u54-pressure-cuda-1g \
  --pool-bytes 1073741824 --page-side 256 \
  --ratios 0.5,1,2,4,8 --rounds 3 --seed 7 --device cuda
```

The HBM budget remains fixed across every point. The runner expands the
logical page working set to the requested ratio, replays the same deterministic
hot/cold access shape, verifies every page read against its expected contents,
and records residency hits/misses, evictions, uploads, readbacks, peak resident
bytes and access-latency percentiles. Each point retains its own
`baseline_summary.json`, `resource_events.jsonl` and `cost_report.json`.
The sweep writes `hbm_pressure_summary.json` and a compact CSV.

CPU mode uses `BytearrayDeviceBackend` and is only an allocator/correctness
smoke; its latency is not GPU performance. CUDA access latency is host wall
time around page prefetch plus synchronized readback. Use the U5.3 Nsight
Systems workflow to separate actual GPU kernel execution and memcpy intervals.
A pressure point is accepted only if all page reads match and resource
accounting returns to zero after Runtime close.

## Serving fidelity (inherited quality)

`e4b_recall` asks the serving-side question, not the model-side one: after a fact
is introduced, does a session that was evicted and restored still answer a
recall question as the gap grows, compared with native KV, KV with eviction and
stateless replay? Memory quality itself is MemT-1.0's result
(arXiv:2610.26825); this experiment checks that the serving path preserves it.

```bash
python -m tools.experiments.e4b_recall --sessions 8 --distances 1,2,4,8
```

It is not part of the fixed matrix. The bundled adapted checkpoints ship an
untrained (near-zero) memory block, so their memory arm behaves like a
context-free model; run this on official or trained weights before drawing any
quality conclusion.

## Cost parameters

`cost_probe` times full prefill, KV capture/restore, memory capture/restore and
the per-session footprint at each context; `policy_model` fits the slopes and
derives the context where keeping KV stops paying for itself. Run the probe on
the target hardware before the capacity experiments, and pass an explicit
`--state-dir` so the KV file can be measured.

```bash
python -m tools.experiments.cost_probe \
  --contexts 2048,8192,16384 --state-dir /tmp/memt-state
python -m tools.experiments.policy_model \
  --probe 'tools/experiments/results/cost-probe-*.json' --return-prob 0.5
```

The server-side procedure, outputs and handoff rules are in
[docs/RUNBOOK.md](../../docs/RUNBOOK.md).

## Correctness checks

`verify` drives a live server through the retention contract and asserts exact
equality where the runtime guarantees it:

```bash
python -m tools.experiments.verify --context 2048
python -m tools.experiments.verify --context 2048 --no-lazy-prepare
```

The second command exercises the explicit prepare/fence fallback
(`MEMT_LAZY_PREPARE=0`). The restart checks run last: a published memory
snapshot must restore after a worker restart and reproduce its continuation,
and a KV skip marker must survive in `<state>/kv/rank-<r>/<session>.dropped`
and downgrade the restored session to a memory-only replay, because the
in-process skip set does not survive the restart.

Checkpoint paths default to `$MEMT_MODEL_ROOT` (default `models`, relative to
the current directory); set it or pass `--model` / `--main-model` to point at
local weights.

Run the matrix from `inference/`:

```bash
python -m tools.experiments.matrix
```

Use `--main-model` / `--appendix-model` for other paths, `--only e4` to rerun
one experiment, and `--dry-run` to print the commands.

Results are written under `tools/experiments/results/` and are ignored by git.
Each run writes both a timestamped file and a model-tagged latest file, for
example `latest-e4-fidelity-MemT-Qwen2-0.5B-Initial.json`. The model tag is
derived from the path in `config.json`; a Qwen3.5 appendix run cannot overwrite
the Qwen2 main result.

## Figures

```bash
python -m tools.experiments.plot
```

The script reads the model-tagged latest files and writes PNG/PDF figures to
`inference/figures/`. E1 is a grouped goodput chart, E2 the restore/re-prefill
crossover, E3 the ablation latency bars, E4 the fidelity matrix, E6 per-session
storage growth, and E7 the sensitivity panels.

## Measurement notes

- Single RTX 5090, SGLang 0.5.16, unquantized BF16 weights, greedy decoding
  where exactness is compared. A shared GPU adds run-to-run noise; compare
  arms from the same session rather than absolute numbers across days.
- The session KV device-to-host capture and native close always run inline on
  the scheduler thread. Only the safetensors write and its fsync are deferred
  to the writer thread, which is the default (`MEMT_KV_SYNC=0`);
  `MEMT_KV_SYNC=1` forces that write inline for a durable copy before return.
- The MemT server's default execution is deliberately conservative: radix
  cache, overlap scheduling and both CUDA-graph phases are off. E8 runs MemT
  with the documented recommended configuration (`--execution recommended`,
  graphs + slot reads + memory decode graph) because vanilla SGLang already
  runs with its optimizations on. `--execution legacy` reproduces the eager
  configuration. Reporting a legacy-vs-vanilla gap as a model or memory
  mechanism result is not meaningful: on a 0.5B model most of that gap is
  decode CUDA-graph and prefill-overlap configuration.
- E8 reports query latency and per-turn cost separately. Its workload forces
  an eviction after every round, so a turn is create (restore) + query +
  evict; that is the cost of a working set larger than resident capacity, not
  the cost of a steady-state query. A rank that can hold the session does not
  pay create/restore at all.
- Workloads are synthetic agent sessions. `workloads.load_trace()` accepts a
  TraceLab-shaped replay file; E8 is the real-trace run.
- Hybrid GDN checkpoints (Nano and dense Qwen3.5) restore memory only. Their
  session KV copy is intentionally skipped, so E4's memory+KV arm is reported
  only for the Qwen2 main model.
- The scripts use one process per server and fixed seeds; repeat runs to obtain
  confidence intervals before making statistical claims.


## Deterministic matrix-memory workload traces (U5.3)

Generate a replayable operation trace without running or timing a backend:

```bash
python -m tools.experiments.matrix_workloads \
  --output-dir tools/experiments/results/u53-sparse-zipf \
  --initial-pages 256 --steps 2000 \
  --update-mode sparse --access-pattern zipf \
  --seed 42 --patch-every 250
```

Supported update modes: `fixed`, `append`, `resize`, `sparse`, `local`,
and `full`. Supported access patterns: `steady`, `burst`, and bounded
Zipf-like `zipf`. The output contains `matrix_workload.jsonl` and a manifest
with the exact parameters and SHA-256 trace digest. This is a workload
specification only; it is not a runtime replay or performance measurement.


### Runtime replay adapter

Run a generated trace against the actual matrix-memory Runtime (CPU by default):

```bash
python -m tools.experiments.runtime_workload_replay \
  --trace tools/experiments/results/u53-sparse-zipf/matrix_workload.jsonl \
  --output-dir tools/experiments/results/u53-sparse-zipf/runtime-cpu \
  --page-side 8 --device cpu
```

The adapter executes the trace twice against independent implementations:

- the general matrix-memory Runtime executes append, resize, sparse point writes,
  local page writes, full replacement and reads;
- when the trace contains patch boundaries, the inference matrix runtime executes
  the same operations through its COW `UpdatePlan` transactions, calls
  `InvalidationCoordinator.invalidate()`, rebuilds through
  `InvalidationCoordinator.rebuild()` / `SegmentManager.publish_rebuilt()`,
  and verifies every read plus the final full-matrix state.

The replay report keeps the two paths' operation counts, generation sequence,
read checks and exact final readback separate. It also writes:

- `resource_events.jsonl`: normalized resource events from the shared ledger;
- `resource_cost_report.json`: peak managed bytes, exact / sampled Byte·Seconds,
  transfer volume, transaction outcomes and timing scopes;
- `runtime_replay_report.json`: end-to-end, general-Runtime, inference-Runtime,
  invalidation and rebuild latency distributions, plus a compact combined
  resource-cost summary, per-object event counts and per-object cost summaries.

Latency scopes are deliberately separate: general Runtime timings exclude
inference execution; inference operation timings exclude the general Runtime;
invalidation and rebuild are reported independently. The end-to-end trace-event
latency includes both paths where both are invoked.

The inference replay currently uses a bounded CPU `PageManager` for correctness;
`--device cuda` exercises the general matrix-memory Runtime's CUDA path, not
inference CUDA performance. This does not invoke a model-specific
`PatchInvalidator` or claim end-to-end model serving invalidation.

### CUDA Timeline capture and analysis

On a CUDA host with Nsight Systems installed, capture the general Runtime replay
with CUDA activity and NVTX operation ranges enabled automatically:

```bash
nsys profile --trace=cuda,nvtx -o tools/experiments/results/u53-sparse-zipf/runtime-cuda \
  python -m tools.experiments.runtime_workload_replay \
  --trace tools/experiments/results/u53-sparse-zipf/matrix_workload.jsonl \
  --output-dir tools/experiments/results/u53-sparse-zipf/runtime-cuda-output \
  --page-side 8 --device cuda
```

Export the capture to SQLite and analyze the observed GPU activity:

```bash
nsys export --type sqlite \
  --output tools/experiments/results/u53-sparse-zipf/runtime-cuda.sqlite \
  tools/experiments/results/u53-sparse-zipf/runtime-cuda.nsys-rep

python -m tools.experiments.cuda_timeline_report \
  --sqlite tools/experiments/results/u53-sparse-zipf/runtime-cuda.sqlite \
  --replay-report tools/experiments/results/u53-sparse-zipf/runtime-cuda-output/runtime_replay_report.json \
  --output tools/experiments/results/u53-sparse-zipf/cuda_timeline_report.json
```

The analyzer reports kernel execution duration and busy-time union separately
from CUDA Runtime/Driver API duration, memcpy volume and NVTX replay ranges. It
also attributes kernel and memcpy intervals to matching `u53:` NVTX ranges by
time overlap, including operation labels and per-range transfer bytes. This is
interval attribution: nested event/general/inference ranges can include the same
GPU activity and must not be summed as exclusive work.

Busy time is computed per device before aggregation, so simultaneous activity
on different GPUs is not incorrectly collapsed into one wall-clock interval.
It uses SQLite schema introspection because Nsight export columns vary by
version. Kernel execution values come only from GPU activity records; host
launch API duration is never presented as kernel time. The inference replay is
still CPU correctness coverage and is not included in this CUDA capture.


## U6.7 Tenant borrow → revoke → reclaim control-path experiment

Run the end-to-end two-tenant control-path smoke experiment:

```bash
cd ~/memt/inference
python -m tools.experiments.tenant_fairness_experiment \
  --device cpu \
  --output tools/experiments/results/u67-tenant-borrow-cpu.json
```

On the target CUDA host, run the same control path against the actual CUDA DevicePool:

```bash
cd ~/memt/inference
python -m tools.experiments.tenant_fairness_experiment \
  --device cuda \
  --output tools/experiments/results/u67-tenant-borrow-cuda.json
```

The runner:
- creates two real MatrixRuntime PageVersions owned by separate tenants in a fixed 512-byte DevicePool;
- verifies the borrower cannot read the owner's immutable PageVersion without a Lease;
- grants a MemT borrow Lease and performs a real ResidencyAuthority / StateCoordinator resident read;
- records baseline and borrowed demand-satisfaction / Jain fairness reports;
- requests owner return, waits for the borrower DeviceLease fence, confirms return, and executes the exact owner-page reclaim through U6.5;
- checks the generation-qualified physical allocation and PhysicalLedger claim are actually retired.

This is a two-tenant control-path correctness experiment, not a statistically powered fairness benchmark. CPU timing is host-side only. CUDA mode validates the same path but does not report kernel throughput or GPU utilization. U6.7's full experiment matrix still needs multiple tenant counts, quota weights, access skew, burst/steady phases, repeated trials, and confidence intervals.


## U6.7 multi-tenant workload matrix specification

Generate reproducible workload inputs for 2/4/8/16 tenants under steady, burst, and Zipf access patterns:

```bash
cd ~/memt/inference
python -m tools.experiments.tenant_fairness_workloads \
  --output-dir tools/experiments/results/u67-workload-matrix \
  --tenant-counts 2 4 8 16 \
  --patterns steady burst zipf \
  --steps 1024 --seed 7
```

The generator writes one JSONL trace per case and a manifest with exact parameters and SHA-256 hashes. Each record carries tenant identity, page identity, demand bytes, weight, and phase. This output is explicitly marked `workload_specification`; it contains no measured outcomes and must not be used as evidence of fairness or throughput. The next integration step is to replay these tenant-tagged operations through the real admission/Lease/reclaim path under one shared bounded DevicePool.


### U6.7.2 replay ownership fields

Tenant fairness trace events include both `tenant_id` (requester) and `page_owner_tenant_id` (physical owner), plus a stable `request_id`. The deterministic owner mapping is `page_id % tenant_count`. This enables the replay layer to distinguish owner reads from cross-tenant reads and require a real BorrowLease for the latter. These are input fields only; admission, lease, residency, reclaim, and fairness outcomes must be measured during replay.


### U6.7.2 shared-runtime tenant replay

Run one generated tenant trace through the real shared GMMR/MemT control path:

```bash
python -m tools.experiments.tenant_fairness_replay \
  --trace tools/experiments/results/u67-workload-matrix/u67-t2-steady-s7.jsonl \
  --output-dir tools/experiments/results/u67-replay/t2-steady \
  --device cpu
```

The runner creates one Runtime and one bounded DevicePool for all tenants, materializes each tenant's pages through the native residency manager, and routes each trace event through ResidencyAuthority. Cross-owner reads require a real BorrowLease; the runner revokes and confirms return after the read fence. It then invokes ReclaimPlanner and TenantReclaimExecutor for an actual GMMR page retirement. Outputs are `outcomes.jsonl` and `summary.json`.

This first version is explicitly `execution_mode=serial`: it measures real end-to-end read latency and actual served bytes, not queue wait, concurrent fairness, or GPU throughput. The Jain index is computed from observed successful bytes divided by trace demand. CPU mode is control-path correctness; CUDA mode is not a throughput benchmark.


The tenant trace schema also repeats the complete `tenant_weights` map in each event. Replay validates that it is stable and covers every requester and page owner, so weighted quota allocation is preserved even when a Zipf trace contains no requests from a particular tenant.


### U6.7.3 deterministic DRR arrival contention

The tenant workload trace includes deterministic `arrival_ns` values. The replay groups simultaneous arrivals, submits all currently queued `Operation` objects to the real `StateCoordinator.choose()`, and dispatches the selected operation through `ResidencyAuthority.read(..., preselected=True)`. This exercises the coordinator's actual deficit selection instead of a second, shadow DRR implementation. Per-request queue wait is measured from enqueue to grant selection and reported separately from read latency.

The current StateCoordinator intentionally permits one outstanding grant. Therefore this phase measures simultaneous-arrival contention and DRR selection under serialized grants; it does not claim overlapping execution, concurrent CUDA kernels, or full asynchronous arrival during an in-flight grant.

The per-request outcome also records `dispatch_index`, `queue_depth_at_selection`, `eligible_tenant_count`, and the coordinator deficit snapshots before/after selection. These fields make DRR decisions auditable against the actual runtime state.
