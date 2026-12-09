# Real trace and external baselines

This note covers the two things the local phase can prepare ahead of the server
phase: the real agent trace used by E8, and the external serving baselines that
claim H1/H2 against. Everything here is a serving-path comparison on the
adapted shells; no model-quality claim is made.

## Real trace

E8 replays the public TraceLab coding-agent trace (CC BY 4.0):

```bash
mkdir -p <data>/traces
curl -L -o <data>/traces/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
```

The adapter (`workloads.load_tracelab`) preserves the **arrival shape** — number
of rounds, appended tokens per round, think gap, session order — and maps each
length to deterministic token ids. It does not replay prompt text: E8 measures
the serving path on the trace's shape, not its content.

Eligibility on the released trace (checked 2026-12-08):

| steps | max round tokens | eligible sessions |
| --- | --- | --- |
| 6 | 8192 | 0 |
| 6 | 16384 | 16 |
| 6 | 32768 | 137 |

The defaults of `e8_trace_baseline` are therefore `--steps 6
--max-total-tokens 32768`, and both the MemT and the baseline servers are
started with `--max-prefill-tokens 32768`; the earlier 8192/4 defaults produced
no eligible sessions on this trace.

```bash
python -m tools.experiments.e8_trace_baseline \
  --model "$MODEL" --base-model "$BASE" \
  --trace <data>/traces/syfi_coding_trace.jsonl.gz \
  --sessions 16 --steps 6 --max-total-tokens 32768 \
  --capacity 2 --baselines hicache
```

## Baselines

All baselines run **one at a time on the same GPU** and are replayed with the
same sessions and window as MemT.

| baseline | what it exercises | status |
| --- | --- | --- |
| `hicache` | vanilla SGLang hierarchical KV cache | runnable locally (default) |
| `lmcache` | LMCache multi-process CPU-tier KV store | runnable locally (0.4.7) |
| `mooncake` | HiCache with a Mooncake store backend | needs a Mooncake master; server stage |
| vLLM APC | request-prefix cache in a separate stack | own environment, not wired |

### LMCache

The installed SGLang (0.5.16) imports `lmcache.integration.sglang.*`, which was
removed in LMCache 0.5.x; pin **0.4.7**. Install it without letting pip move the
SGLang/Torch pins, then add the small missing runtime deps:

```bash
pip install --no-deps lmcache==0.4.7
pip install py-cpuinfo aiofile sortedcontainers blake3 opentelemetry-sdk
pip install cupy-cuda13x   # match torch.version.cuda; cu12x builds for CUDA 12
```

Validated locally on 2026-12-08 (Qwen2.5-0.5B, CUDA 13, 4 GB CPU tier): the
server reached `/health` 200, the daemon registered 24 KV layers, stored 256
tokens on the first request, and the second request reported
`cached_tokens=399`.

Start the MP daemon (this owns the CPU tier and survives server restarts).
`--disable-observability` avoids the optional Prometheus exporter chain, which
is not installed and is not needed for the baseline:

```bash
LMCACHE_DISABLE_BANNER=1 lmcache server \
  --host 127.0.0.1 --port 5556 --l1-size-gb 4 --eviction-policy LRU \
  --disable-observability
```

The daemon also opens an HTTP control port on `0.0.0.0:8080`.

If the shell exports a toolchain `LD_LIBRARY_PATH` that shadows the system
`libstdc++` (the FlashInfer JIT then fails with `GLIBCXX_3.4.26 not found`),
launch the server with a clean path: `env -u LD_LIBRARY_PATH python -m
sglang.launch_server ...`.

Then run E8 with the bundled MP config:

```bash
python -m tools.experiments.e8_trace_baseline \
  --model "$MODEL" --base-model "$BASE" \
  --trace <data>/traces/syfi_coding_trace.jsonl.gz \
  --sessions 16 --steps 6 --max-total-tokens 32768 \
  --capacity 2 --baselines hicache,lmcache
```

`tools/experiments/baselines/lmcache_mp.yaml` only sets `mp_host` / `mp_port`.
The cache lives in the daemon's 4 GB L1 tier, which is the point of the
baseline: it is a KV store with O(context) transfers, not a bounded state.

### Mooncake

SGLang exposes Mooncake as a HiCache storage backend, not as a separate cache:

```bash
pip install mooncake-transfer-engine
SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=tools/experiments/baselines/mooncake_store.json \
python -m tools.experiments.e8_trace_baseline ... --baselines mooncake \
  --mooncake-config tools/experiments/baselines/mooncake_store.json
```

The template assumes a co-located store with `protocol: tcp` (no RDMA on the
workstation) and `standalone_storage: true`. On the server, point
`master_server_address` at the Mooncake master and use `rdma` where available.
A standalone run without a master is the one piece not yet validated locally;
treat it as a server-stage baseline until it reports a healthy store.

### HiCache

The default baseline is a vanilla SGLang server with
`--enable-hierarchical-cache`, ratio 2, write-through. It is the fair
external KV-centric path for the same-size base model.

## Fairness rules

1. One server at a time; no MemT server and baseline server co-resident.
2. Same base model, same `--context-length`, same `--max-prefill-tokens`, same
   output length, same trace slice and same session order.
3. Use the same window for both arms; a co-scheduled training job moves absolute
   numbers, so compare same-window p50/p95, not across days.
4. E8 now records `sglang`, `lmcache` and `mooncake` versions in the result JSON.
   Record the daemon/master commands in `run.txt` as the runbook requires.
5. A baseline that fails to start must be reported as unsupported, not silently
   dropped; the arm label in the result names the baseline that produced it.

## Known limits

- LMCache 0.4.7 is pinned because 0.5.x dropped the SGLang adapter; re-check on
  every SGLang upgrade.
- The local LMCache daemon is a 4 GB CPU tier on one host, not a distributed
  store; it understates a production LMCache deployment.
- Mooncake needs a master service (or a validated standalone store) and RDMA for
  its intended regime; TCP on one GPU is a functional check, not a performance
  claim.
- vLLM APC needs its own environment and an OpenAI-compatible replay; it is not
  implemented here.
