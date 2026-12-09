# R4.1 — MemT native CUDA integration with live VABP

## Branch baseline

- GMMR: `AURORAIST/gmmr`, unified branch `research/r4.2-prep-a`, dependency code commit
  `858408ec23fcac45a9084bfd0aef6ba828f9e014`.
- Unified GMMR Prep-A code baseline: `858408ec23fcac45a9084bfd0aef6ba828f9e014` (later commits on the branch update documentation only).
- Original R4.1 provenance: branch `research/r4-memt-vabp-r35`, commit
  `76a91f86d990af3dbdc1a35cea1f6e2a5ef3d3e9`; this branch diverged from the
  latest R3.5 line and is not the current dependency pin.
- MemT: `AURORAIST/memt`, branch `integration/gmmr-r4-vabp`, based on
  `integration/gmmr-native-r2`.

Install the unified GMMR R4.2 Prep-A branch before importing the MemT integration:

```bash
git clone https://github.com/AURORAIST/memt_stack.matrix_memory.git
cd gmmr
git fetch origin research/r4.2-prep-a
git checkout 858408ec23fcac45a9084bfd0aef6ba828f9e014
pip install -e .
```

## What R4.1 connects

The native MemT commit path can opt into:

```python
MemoryRuntime(
    pool,
    gmmr_runtime=gmmr_runtime,
    gmmr_page_bytes=head_bytes,
    gmmr_native=True,
    gmmr_pipeline=True,
    matrix_memory_vabp=True,
    gmmr_ready_window=head_count,
)
```

The default remains unchanged: `matrix_memory_vabp=False`.

The call chain is:

```text
MemoryRuntime._execute_matrix
  -> MemTMatrixAdapter.execute_gmmr_native
    -> execute_native_forward
      -> GMMRMemoryStep.write_native_heads
        -> stage_prepared_heads
          -> execute_live_page_pipeline
            -> ResourceObservation
            -> resource-feasibility filter
            -> missing-PageVersion-byte selection
            -> existing two-slot Page pipeline
```

### Correctness boundaries

1. The GMMR slot is one flat MemoryObject, but a MemT forward invokes one
   Layer at a time. The adapter supplies only the current Layer's Head Page
   coordinates to the live scheduler. The selector cannot dispatch another
   Layer's pages. If the current Ready Window is fully blocked, GMMR's deferred
   scan remains restricted to this same coordinate subset.
2. Each Head output depends on its own immutable source PageVersion. The
   callback index remains the original Head index, so read outputs are written
   back to the same logical position even when dispatch order changes.
3. The GDN-2 recurrence, projection, WY preparation, and per-Head kernel are
   unchanged. No token/chunk recurrence is reordered.
4. The two-slot path uses a distinct TileScratch arena per in-flight Head.
   Query/cast operands use phase 1; scan-key operands use phase 2. This avoids
   reusing the old layer-wide monotonically numbered scratch phases after
   VABP reorders Heads.
5. Every Layer writes into the same candidate Transaction. The scheduler only
   stages Pages; it never commits or publishes. The original MemoryStep still
   performs one commit after all required Layers succeed.
6. Any Page/Kernel failure marks the candidate failed and follows the existing
   transaction abort path.

The live scheduler first excludes Tiles blocked by the current DevicePool
observation, then compares missing source PageVersion bytes among feasible
Tiles. It reuses GMMR's DevicePool, residency manager, leases, streams and
Events; it adds no allocator or resource manager.

## Real checkpoint regression

Added:

`inference/tests/integration/matrix_memory_vabp_checkpoint.py`

It loads actual Qwen MemT memory blocks from a local checkpoint and runs three
arms with the same weights and inputs:

- `resident`: existing MemT paged runtime.
- `gmmr-fifo`: GMMR native two-slot pipeline, FIFO Head order.
- `gmmr-vabp`: same GMMR native pipeline, live VABP Head selection.

It runs a query and a commit, compares residual outputs and final per-Layer
states, and records query/commit latency, commit H2D bytes/count, evictions,
live scheduler reports (including deferred-scan candidate count and deferred-coordinate queue peak), DevicePool capacity and CUDA allocator peaks. On the
VABP arm it also injects a failure at the second Head launch, aborts the
candidate, and verifies that the published slot, Manifest, content version
and every Layer state remain unchanged.

The harness creates a controlled warm-tail residency pattern before commit.
This isolates the question R4 needs to answer: does PageVersion-aware
reordering avoid re-uploading already resident Head Pages under pressure?
It is a controlled scheduler experiment, not a claim about natural production
access distributions.

### Run

From the MemT repository:

```bash
git checkout integration/gmmr-r4-vabp
cd inference
PYTHONPATH=. python tests/integration/matrix_memory_vabp_checkpoint.py \
  --checkpoint /path/to/local/qwen-memt-checkpoint \
  --output results/r4-vabp.json \
  --layer-count 2 \
  --device-pool-pages 16 \
  --warm-pages 4
```

For the fixed 1 GiB operating budget, replace the page-count option with:

```bash
--device-pool-bytes 1073741824
```

Use `--layer-count 0` to load all configured MemT layers if the checkpoint,
Host budget and GPU can support it. Use `--require-transfer-win` only when
running the constrained warm-residency experiment; a strict transfer win is
not expected when the entire working set fits or no warm Pages survive.

The checkpoint script is a correctness and counter probe. Its latency
measurements are single-run observations, not a statistical speedup claim.
For performance conclusions, repeat the workload with the warmup, trial count,
median/P95 and confidence-interval procedure in the GMMR
[R3.5 performance measurement protocol](https://github.com/AURORAIST/gmmr/blob/research/r4.2-prep-a/docs/design/R3.5_Performance_Measurement_Protocol.md).

## Targeted regression commands

CPU-backed MemT-to-GMMR integration (selection order, Head-index mapping,
two-slot staging and rollback):
```bash
cd inference
PYTHONPATH=. python -m unittest tests.matrix.test_matrix_memory_vabp -v
```

GMMR coordinate-subset selection:

```bash
python -m unittest \
  tests.planning.test_live_pipeline.LivePipelineTests.test_live_pipeline_reorders_only_within_declared_coordinates -v
```

MemT option validation:

```bash
cd inference
PYTHONPATH=. python -m unittest \
  tests.state.test_matrix_memory_forward.ExternalForwardTests.test_live_vabp_requires_native_pipeline_and_positive_window -v
```

## R4 acceptance gates

R4.1 is implementation-complete only after the following evidence is collected
on a real CUDA host:

- resident vs GMMR FIFO: exact residual and final-state equality (or a
  separately justified numerical tolerance);
- GMMR FIFO vs GMMR VABP: exact residual and final-state equality;
- DevicePool allocation remains within its configured capacity;
- per-Layer live reports agree with measured DeviceResidency upload counters;
- VABP reduces commit H2D bytes for a workload with surviving warm Pages;
- an injected mid-pipeline failure leaves the published source Manifest and
  content version unchanged.

## Relationship to the GMMR R3.5 protocol

The three-arm checkpoint experiment above isolates MemT integration and the
scheduler effect while holding the GMMR two-slot pipeline fixed. It does not
replace GMMR's four-mode FIFO/VABP × serial/pipeline benchmark matrix in
`docs/design/R3.5_Performance_Measurement_Protocol.md`, and it does not prove
physical H2D/Compute/D2H overlap. Keep the MemT correctness/transfer result and
the generic GMMR scheduler/pipeline performance result as separate claims.

## Explicit limitations

- This is real MemT memory-block/kernel integration, not a full backbone
  generation run or an SGLang serving deployment.
- The native path remains single-sample, BF16, CUDA and single-rank.
- Multi-user fairness is out of scope.
- Without an `ExternalCudaEnvelope`, residual assembly and some model-side
  tensors remain ordinary PyTorch allocations. DevicePool capacity is a hard
  bound on GMMR-managed allocations, not a claim that total process HBM is
  bounded by that number.
- R3.4's two-slot pipeline is reused; this work does not claim a throughput
  improvement until measured.
- The CPU coordinate-subset and MemT-to-GMMR transaction regressions, plus
  the CUDA checkpoint harness, are present in the branches. They have not been
  executed in this session: this session had GitHub source access but no local
  project checkout or CUDA runtime for running them. No remote CI workflow was
  triggered. Do not mark R4.1 GPU acceptance complete until the commands above
  produce and archive their results.
