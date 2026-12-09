# R2c — Execute semantic Page plans (experimental)

PageOutputPlan now has a synchronous serial execution path. It acquires
unique input PageDeviceLeases by frozen identity, allocates a private
transaction candidate and optional uint8 workspace from the same DevicePool,
calls a trusted output-writing kernel, then fences and stages the Page.
Neither execute_page_tile nor execute_page_output_plan commits. The caller
owns publication and the Snapshot lifetime. The full plan preflights all
tiles; per-tile execution is useful for a layered adapter and validates its
own tile. A failure poisons the Transaction and cleanup is retried by
rollback if necessary.

Allocation order is inputs, candidate, workspace. Inputs remain immutable
and the callback must not retain borrowed views or submit work on a different
stream. ReadFragment supports noncontiguous logical reads without forcing
a dense gather. Kernel-declared scratch must fit the supplied workspace;
external tensors/allocations are outside this bound. No async overlap,
general DAG, implicit PageTable construction, or reduction executor here.

MemT uses one whole Head per Page and can use separate dense pointers for
the two head buffers, rather than allocating an indirect address table.
The native recurrent scan is the first integration target; shared
projection/WY preparation and residual/output normalization remain outside
the bounded state-scan primitive. No claim of end-to-end HBM admission.

Focused tests added in tests/execution/test_page_output_executor.py.
Execution validation pending; no CUDA or MemT model result claimed.
