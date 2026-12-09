# Experiment runbook

Rules for the server phase:

- **Current phase: local.** Run the commands on the RTX 5090 node against the
  adapted shells. Hand this runbook to the operator only after the local phase
  passes; until then the author is the operator.
- **The operator runs commands and returns the results directory. Nothing else.**
  No manual tables, no summarising, no editing JSON. Analysis is scripted and
  done by the author of the paper.
- Every run is identified by the git commit, the model path, the server
  (GPU count and memory) and the exact command line. Put them in a
  `run.txt` next to the results.
- Serve one experiment at a time; do not share a GPU with another job.

## Outputs

All scripts write to `inference/tools/experiments/results/`:

- `p1-pressure-<timestamp>.json` and `latest-p1-pressure-<model>.json`
- `cost-probe-<timestamp>.json`
- `policy-model-<timestamp>.json`
- `e4b-recall-<timestamp>.json`
- `e8-baseline-<timestamp>.json`

After a run, archive the whole directory:

```bash
tar czf memt-results-$(date +%Y%m%d-%H%M).tgz -C inference/tools/experiments results run.txt
```

`run.txt` must contain `git rev-parse HEAD`, `nvidia-smi`, `uname -a`, and the
commands used.

## Experiments

| id | claim | command | key outputs | metrics |
| --- | --- | --- | --- | --- |
| E0 | cost model parameters | `python -m tools.experiments.cost_probe --contexts 2048,8192,24576,65536` | `cost-probe-*.json` | prefill ms/token, KV capture/restore ms/token, memory capture/restore ms, state MB |
| E1 | H1 capacity | see below | `p1-pressure-*.json` | sessions at p95 SLO, sessions/GB, goodput, settled p95 |
| E2 | H2 inversion | `p1_pressure` with fixed arms and pressure | `p1-pressure-*.json` | KV vs memory steady latency, restore p95, recompute tokens/turn |
| E3 | policy sensitivity | `p1_pressure` with `--kv-retain-max-tokens 0,4096,16384` and `--capacity` sweep | `p1-pressure-*.json`, `policy-model-*.json` | predicted vs observed crossover, oracle gap |
| E4 | H3 safety | `verify` plus fault injection (below) | pass/fail log | invariant violations, silent-change rate |
| E5 | baselines / generality | `e8` plus external baselines | `e8-baseline-*.json` | same as E1, per baseline |
| E6 | overhead | `p1_pressure` at 8k, 8 sessions, no eviction | `p1-pressure-*.json` | p50/p95, throughput |

E1 (capacity, the headline):

```bash
python -m tools.experiments.p1_pressure \
  --model "$MODEL" --arms memory,kv,adaptive,native,hicache \
  --contexts 8192,24576,65536 --loads 16,32,64 \
  --capacity 2 --steps 3 --repeats 2 --seed 42 \
  --kv-retain-max-tokens 0
```

Repeat with `--capacity 0` (no eviction) for the resident envelope. Report
sessions at SLO, not raw throughput.

E2/E3 (inversion and policy):

```bash
python -m tools.experiments.p1_pressure \
  --model "$MODEL" --arms memory,kv,adaptive \
  --contexts 8192,24576,65536 --loads 16,32 \
  --capacity 2 --steps 3 --repeats 2 --seed 42 \
  --kv-retain-max-tokens 4096
```

Run E0 first: `policy_model` needs the measured thresholds.

E4 (protocol):

```bash
python -m tools.experiments.verify --model "$MODEL" --context 2048
python -m tools.experiments.verify --model "$MODEL" --context 2048 --no-lazy-prepare
```

Fault injection (operator):

1. Start `verify --keep` in one terminal.
2. During an eviction, `kill -9` the worker process; restart the server.
3. Re-create the session and check `restored`/`degraded` and the delta output.
4. Delete a `.kv` file while its `.dropped` marker stays; create must report
   `retain_kv=false` and a full replay, not a stale KV restore.

E5 (baselines): `e8` covers HiCache on a real trace. LMCache, Mooncake and
vLLM APC run in their own environments on the same GPU; record their commands
and versions in `run.txt`.

E6 (overhead):

```bash
python -m tools.experiments.p1_pressure \
  --model "$MODEL" --arms memory,kv,hicache \
  --contexts 8192 --loads 8 --capacity 0 \
  --steps 3 --repeats 2 --seed 42 --kv-retain-max-tokens 0
```

## Metrics

- **settled p95**: steady-state turn latency excluding the cold first prefill
  (`settled_latency_p95_ms`). This is the SLO input; state the SLO explicitly.
- **sessions at SLO**: largest `--capacity` where settled p95 stays under the
  SLO across repeats.
- **sessions/GB**: `capacity / (state MB per session)`, using the measured
  `kv_mb` and `mem_mb` from E0, not a theoretical number.
- **goodput**: settled turns/s at the SLO (`steady_goodput`).
- **restore p95**: create latency for evicted sessions (`create` timing in E0,
  or spilled-turn latency in P1).
- **recompute tokens/turn**: `sent_tokens_mean` (replay arms) versus delta
  tokens for the memory arms.
- **degraded rate**: fraction of creates with `degraded=true`; must be explained
  by a dropped marker, never silent.
- **success rate**: `success_rate` in P1; anything below 1.0 is a correctness
  incident, not a performance result.

## Weights and memory budget

The official family is large; the smallest is `MemT-1.0-Nano` (Qwen3.6-35B-A3B,
36B total, 3B active, 451M memory parameters, 10M state). Flash (288B) and Pro
(554B) are out of scope for a single node.

| GPU budget | Nano (36B, BF16 ~72 GB) | notes |
| --- | --- | --- |
| 2 x 80 GB | BF16 with `--tp 2` | preferred for the paper runs |
| 1 x 80 GB | BF16 is tight (72 GB weights + KV) | short context, few sessions |
| 2 x 48 GB | BF16 with `--tp 2`, tight | short context |
| 1 x 48 GB or less | does not fit | mechanism runs on the adapted 0.5B/0.8B shells |

Weight quantization is **not available** in the MemT runtime today:
`memt_stack.inference/validation.py` requires `quantization=None`,
`docs/INTEGRATION_CONSTRAINTS.md` says "no quantization", and the native
profiles require unquantized BF16 weights. The memory manager reduces
per-session state (KV), not weight memory, so it cannot make a 36B BF16
checkpoint fit a 32 GB card. KV-side reductions that do apply:
`--kv-cache-dtype fp8_e4m3`, `--context-length`, `--max-total-tokens`,
`--mem-fraction-static`, `--max-running-requests`.

Download:

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
huggingface-cli download MemTensor/MemT-1.0-Nano --local-dir /models/MemT-1.0-Nano
```

Check the model card license before redistributing weights. To cut memory, only
the KV side is open today (see the table above). A quantized backbone with a
BF16 memory block would be a runtime feature: `validation.py` currently rejects
it, and the memory kernels would have to be shown to work with reduced
precision. Do not attempt it as a configuration change.

## Handoff checklist

Operator:

1. `git fetch && git checkout <commit>`; record `git rev-parse HEAD`.
2. Download or mount the weights; record the path and size.
3. Run E0, then E1, E2, E4, E6, then E5. Do not change flags between repeats.
4. Archive `results/` plus `run.txt` and send the archive back.

Author: parse the archive with `policy_model`, the E4 pass/fail log and the
figures; no number is taken from a chat message or a screenshot.
