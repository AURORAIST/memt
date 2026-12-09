# R7.6 — MemT Native Pipeline Candidate Adoption

Status: implementation and CPU integration tests added; real CUDA checkpoint acceptance pending.  
GMMR dependency: `AURORAIST/gmmr` branch `research/r7-candidate-ownership`, Candidate Adoption implementation at commit `5b6e3a783239900e0b8bcf1b6295d677b3d4907f` and dual-slot Pipeline integration at `526f6ddb0c49e1d6d1b003873122b194d10ce313`.  
MemT base: `integration/gmmr-r4-vabp` at `5769e8ce3354d1e941103afa919c523228dce9fa`.

## Scope

R7.6 connects GMMR R7.5 backed-output retention to MemT's existing native Head Page two-slot Pipeline. It does not change GDN-2 recurrence, WY preparation, model projections, Head ordering semantics, slot publication or MemT's transaction boundary.

`MemT native Head kernel → GMMR dual-slot PageOutputPipeline → StageReceipt → Candidate Registry → MemT transaction commit → PageVersion adoption`

The optimization is opt-in. The default remains disabled.

## Runtime API

`MemoryRuntime(..., gmmr_retain_backed_outputs=False)`

Setting it to true requires explicit external GMMR storage, `gmmr_native=True`, and `gmmr_pipeline=True`. The attached GMMR Runtime must expose the R7.5 `retain_backed_outputs` capability. The option does not silently enable native GMMR or VABP.

## Correctness boundary

- Only completed native output Head Pages are eligible for retention.
- Pipeline output uses Transaction `_put_staged_page` and its actual StageReceipt.
- GMMR retires the producer output Lease before ownership transfer.
- Candidate remains private until the existing MemT commit publishes the candidate slot root.
- A later Head/Layer failure aborts the same transaction; no Layer publishes independently.
- A subsequent same-slot query measures whether adopted PageVersions avoid H2D.
- Capacity pressure may reclaim candidates. Adoption is an optimization, not a correctness dependency.
- If a Candidate cannot be retained/adopted, MemT still publishes the exact staged Host-backed content.

## CPU regression

`inference/tests/matrix/test_matrix_memory_vabp.py` adds a real GMMR CPU-runtime integration case. It checks that two MemT Head outputs enter Candidate Registry, are adopted after the one transaction commit, preserve original Allocation ID/generation, and do not cause an upload during commit.

This is not CUDA validation. The CPU backend does not establish CUDA Event or Pinned DMA correctness.

## Real checkpoint acceptance

Run from the MemT `inference` directory with GMMR R7.5 installed/importable:

```bash
PYTHONPATH=. python tests/integration/matrix_memory_vabp_checkpoint.py \
  --checkpoint /path/to/local/qwen-memt-checkpoint \
  --output results/r7.6-candidate-adoption.json \
  --layer-count 2 \
  --device-pool-pages 16 \
  --warm-pages 4 \
  --candidate-adoption
```

For a strict transfer-win requirement, add `--require-adoption-win`. Do not require it by default: whether every output Page remains resident depends on actual Head count and DevicePool capacity.

The harness adds a paired `gmmr-vabp-adopt` arm and compares all query, commit, final-state and post-commit query outputs against ordinary GMMR-VABP. It records adopted Candidate count/bytes, first post-commit query H2D bytes/count, and verifies rollback leaves no retained Candidate after an injected later Head failure.

The direct R7.6 comparison is `gmmr-vabp` versus `gmmr-vabp-adopt`. Resident vs GMMR remains a broader system-path comparison.

## Acceptance status

| Gate | Status |
|---|---|
| MemoryRuntime opt-in and validation, including VABP dependency | Implemented |
| MemT native pipeline option wiring | Implemented |
| CPU Head-level Candidate adoption regression | Added; not run in this editing session |
| Paired real-checkpoint adoption arm | Implemented |
| CUDA numerical parity | Pending |
| Post-commit H2D reduction | Pending |
| Real CUDA failure rollback | Pending |
| End-to-end performance claim | Not established |

Do not mark R7.6 CUDA-accepted until the checkpoint JSON is generated on a CUDA host and reviewed.
