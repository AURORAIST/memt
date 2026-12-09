# R2b — Semantic dependency to physical Page planning

Base: R2a (28cd825754894635eda9745adb34fd33b9b340b2).

## Scope
Reuse Adapter SPI, Region, PageResolver and the AccessPlan alignment rule.
The existing map AccessPlan assumes equal shape and page grids; its halo and
region built-ins do not express arbitrary source Regions across matrices.
PageOutputDecomposition is an opt-in extension for independently computed
full-output-Page kernels with immutable snapshot inputs. It is not a second
storage/cache system or a replacement for StreamingExecutor.

The adapter certifies legality via validate_output, declares all read Regions
and the managed workspace bound. It must not shrink required dependency axes
to fit a pool. GMMR resolves each read into physical fragments and unique
PageVersion IDs, including whole-page bytes for partial intersections.
Each output Page is a tile for this stage. Repeated read references to the
same immutable PageVersion within a tile share one input allocation.
Different versions of the same coordinate do not share that allocation.

Plan construction is advisory. preflight checks all output tiles lazily.
The caller owns bound Snapshots, must keep them open through execution and
must match the output descriptor to its transaction. The planner never
allocates buffers, changes residency, or publishes. It assumes a fresh pool
and a fixed input/candidate/workspace allocation order; fragmentation,
concurrent owners, Host source staging, or storage exhaustion can still
reject actual execution. Only the candidate Host-window requirement is
checked here. Kernel math and undeclared allocations cannot be verified.
No arbitrary DAG, reductions, partial output-page writes or async pipeline
in this extension. Existing execution paths are unchanged.

## MemT first integration: whole head, not arbitrary flat pages
The MemT Qwen reference computes snapshot_read = q @ S. Its WY update is
U - W S followed by decay(S) + K^T (U - W S), separately for each head.
Read/update need the complete K dimension. The existing MemTMatrixAdapter
already has a head-subset staged path; reuse its algebra rather than writing
a different memory algorithm.

R1 stores each slot as a flat vector in layer/head order. For uniformly sized
heads of shape (K,V), configure page_bytes = 4*K*V, and require exact
head-boundary alignment. Each full output Page reads one whole source head
from the pinned published/candidate Snapshot. Never pass a flat Page that
crosses two heads to a native head kernel. Reject mixed head geometry for
this first path; a later layout can pad heads or group objects transactionally.
Shared projected inputs, WY transforms, read accumulation, final normalization
and projection have their own lifetimes; all managed scratch must be budgeted.
The adapter must preserve the original numerical order, including final
normalization after all head outputs have been collected. Column subtiles
are mathematically possible in parts of the recurrence but are NOT enabled
until kernel layout, reduction/normalization and rounding are established.

R2c will connect these declarations to real leased input views and candidate
buffers and implement output-pointer kernels. Query-only execution needs a
separate read/reduction contract (no candidate allocation).

## Validation
Focused planner tests are committed but not executed in the current sandbox.
No CUDA or MemT end-to-end claim.
