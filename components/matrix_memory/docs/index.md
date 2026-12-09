# GMMR

GMMR is an algorithm-independent management/runtime layer for matrix-shaped
memory state. It separates logical matrix and Page semantics from physical
Host/HBM storage, immutable versions, transactions, residency and bounded GPU
execution.

- [Quickstart (Chinese README)](https://github.com/gmmr-project/gmmr/blob/main/README.md)
- [Normative specification](spec/v2.0/MatrixMemory_Specification_v2.0.md)
- [Acceptance matrix](spec/v2.0/Acceptance_Matrix.md)
- [Roadmap](ROADMAP.md)
- [API reference](api.md)

## R3 research project

- [R3 complete research project and experiment readiness plan (Chinese)](design/R3_Research_Project_Master_Plan_CN.md)
- [R3.5 performance measurement protocol](design/R3.5_Performance_Measurement_Protocol.md)
- [R3.5 experiment decision matrix](design/R3.5_Experiment_Decision_Matrix.md)
- [R4.1 MemT Native VABP integration](design/R4.1_MemT_Native_VABP_Integration.md)
- [R3.5 Prep-A G1–G3 implementation review](design/R3.5_Prep_A_G1_G3_Implementation_Review.md)

Formal R3.5 performance experiments are blocked until the master plan's Go / No-Go checklist is complete.

## Guarantees

1. Published `PageVersion` objects are immutable.
2. A commit is a single compare-and-swap publication point.
3. Snapshots are GC roots; old versions stay readable until closed.
4. Device memory comes from a fixed-capacity pool; leases and events own lifetime.
5. Budgets cover every managed allocation; exceeding one fails explicitly.

## Non-goals (v2.0)

Async/out-of-order reduction (Q9), multi-process writes to one durable
directory, arbitrary DAG dependency scheduling, and real-CUDA re-validation on
this host (`cuda-pending`). See the specification §12.2 for the exact boundary
and the roadmap for when each gap is reconsidered.
