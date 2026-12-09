# R2b — MemT head-aligned decomposition

GMMR dependency: research/r2-device-candidate at
1f91f0550316982e97eb899addec34782a028603. This branch preserves the
R1 reference backend and adds a planning-only integration.

Use the existing flat slot geometry, but choose page_bytes equal to
4*K*V for uniform FP32 heads. HeadPagePolicy checks that no Page crosses
head boundaries, that all heads have identical geometry, and that the
destination matches the declared layout. It binds a whole source head
to each full output Page and passes an explicitly supplied scratch bound
to GMMR PageOutputPlan. It refuses a mismatched layout rather than guessing
a smaller K dependency.

The native MemT staged implementation already separates heads. Preserve
the original sample-start snapshot read, WY recurrence, final normalization
and output projection. R2c still needs to connect real source/output leases
to kernels with destination pointers. A concrete workspace bound must
account for projection tensors, token/chunk-dependent WY scratch, accumulated
read outputs and other concurrently live storage; this module does not
supply a made-up numerical value. The state update plan is not an end-to-end
forward budget or a query plan.

No change to the default MemoryRuntime path. No execution or CUDA conformance
claim; GMMR package and repository are unavailable in the local sandbox.


## R2c implementation checkpoint

GMMR dependency: research/r2-device-candidate commit
40d36e6ad1d63c8e8e5f62f0e2d737460916ddb8.

The shared state-scan kernels now have a default-on STORE_SNAPS constexpr.
The new prepared-head entry point passes distinct dense h0 and ht pointers
and sets STORE_SNAPS=False, so neither intermediate matrix snapshots nor
an indirect address table are needed for one head. Existing callers keep
the previous default. Both Qwen (fused and nonfused) and DeepSeek nonfused
recurrences are exposed. The entry point uses the original recurrence,
not a new numerical algorithm.

GMMRMemoryStep writer.write_native_head stages one whole head using the
same input Snapshot, candidate Transaction and declared coverage. A failure
invalidates the step. Callers must supply prepared, contiguous, single-head
operands from the trusted existing writer/chunk plan on the same stream.
No per-head final-state Torch allocation is performed by the scan itself.
This is a native state-update primitive, not a complete native forward:
MemoryRuntime still uses the R1 reference route; query residual, projection,
WY preparation, output normalization and all external operand lifetimes
remain to be wired. A zero managed scan workspace is not an end-to-end
HBM budget; internal kernel resources and external tensors are not included.
No numerical equivalence, CUDA performance or integration execution result
has been established. The next step must connect actual model preparation
and residual execution before implementing overlap.


## R2c.3 — opt-in native memory-layer forward

MemoryRuntime(..., gmmr_native=True) opts into the new CUDA layer path.
Use external_storage=True, a managed GMMR CUDA DevicePool on the same
device, and gmmr_page_bytes = 4*K*V with uniform heads. Existing R1 and
native MemT defaults are unchanged. The new path requires single sample,
single rank, eager BF16 CUDA, no graph or legacy TILED. It rejects unsupported
model families instead of silently materializing a dense state.

The original full-sample projection and writer preparation are reused.
Qwen uses the existing read kernel and fused/nonfused WY transforms;
DeepSeek uses its existing prepare_writer and snapshot_read. Per head,
commit computes the residual from the same leased immutable source used by
the scan, then stages output directly into the GMMR candidate. Query uses
a read-only lease, and no candidate allocation. Head reads assemble into
one layer's read output, followed by the original gated normalization.
MemoryRuntime/WorkerSessions retain existing candidate/receipt/publish
barriers. Output projection outside the memory block remains in the model.

No full FP32 layer state or final state tensor is created by this route.
DeepSeek creates a single-head BF16 state temporary for its existing reader;
projection, WY transforms, metadata, read assembly and kernel internal
resources still use external allocations. This is not a hard total HBM
bound. Serial fences remain; no asynchronous overlap. No model numerical
equivalence or CUDA execution has been verified. SGLang CLI integration
remains outside this constructor-level entry point.


## R2d — opt-in native commit overlap

GMMR dependency: research/r2-device-candidate commit
1c746ac684e8b980594d5f9d2ae818fd92ee488a.

MemoryRuntime(..., gmmr_native=True, gmmr_pipeline=True) opts into the
bound-transaction two-slot executor for Commit. It submits one layer's
distinct head coordinates, calls the same prepared-head state scan and
snapshot read on the current model stream, and stages all results into the
same candidate transaction before returning. Every layer drains; no early
publication, no speculative cross-layer overlap. Query-only execution
remains synchronous. Default execution is unchanged. Budget rejection
does not silently switch to serial; select gmmr_pipeline=False explicitly
if the two-slot working set does not fit.

The GMMR executor accounts for two managed state input/output/workspace
sets, pinned staging and the pageable staging window. Projection, WY
preparation, per-head operand slices, DeepSeek BF16 reads and normalization
still use external Torch allocations. Zero scan workspace does not imply
zero total model scratch. R2e must establish complete workspace admission
before a total memory-budget claim.

Source implementation only; no measured CUDA overlap, numerical equivalence
or production forward result. Existing R1 and R2c acceptance remains pending.


## R2e.1 — managed compute scope and external admission

Requires GMMR research/r2-device-candidate commit
0f9344bd96e30cc47a138fef6db10c16c42fa41d or its descendants.

Opt in with MemoryRuntime(..., gmmr_native=True,
gmmr_compute_envelope=ExternalCudaEnvelope(reserved_limit_bytes=...,
incremental_bytes=...)). Either synchronous or double-slot commit is
supported. The envelope must be supplied by the caller; there is no guessed
workspace value. It is a conservative additional PyTorch-reserved-memory
declaration, not an allocator-enforced process or GPU limit.

Before projection, the adapter resolves actual head coordinates and checks
the state working-set estimate plus typed scratch in the same DevicePool.
Read output assembly is a leased BF16 buffer, and DeepSeek reuses one BF16
head conversion buffer across the layer on the same compute stream.
Residual output must not retain borrowed arena storage. Each scope fences
its stream before release; failure keeps its owner reachable through
MemoryStep.close and prevents candidate publication.

Projection, WY transforms, head operands, read kernels' internal outputs,
normalization output, metadata and vendor-library workspace still allocate
outside the managed pool. The caller's envelope includes their additional
reservation, and allocator reservation is checked at entry/exit. This
does not verify intermediate peak, non-PyTorch allocations or a true
hard total HBM limit. No external allocator interception. Default R1/R2
paths remain unchanged. Source implementation; CUDA equivalence and
budget enforcement beyond the managed pool remain unverified.


## R2e.2 — explicit scratch lifetimes

Requires GMMR research/r2-device-candidate commit
173cb7f9cc1384037e74c04f114139c7bd16872b or descendants.

The optional managed compute route now declares a fixed phase sequence:
prepare, read head i, scan head i (Commit only), normalization. Read
assembly stays live through normalization; single-head query staging,
scan key staging and DeepSeek state cast have their actual read/scan
phase intervals. Each query/key buffer reserves FP32 capacity and forms
a typed view matching the source (no precision conversion). Same-stream
copy and kernel order permits address reuse after the previous phase's
last submission. Both serial and two-slot commit paths prepare the managed
scan key only after that head's read has been submitted. H2D/D2H streams
do not touch this scratch arena. The entire arena is fenced on release.

The scope now manages additional contiguous query/key operand slices;
other slices and the full projection/WY intermediates still use Torch
allocations. Dropping read/prepared closures after all head submissions
may shorten external tensor reference lifetimes, but does not guarantee
lower CUDA reserved memory or account for compiler/library allocations.
No claim of observed savings, mathematical equivalence or execution
validation. Without the explicit compute envelope the prior route remains
unchanged. This is not automatic lifetime analysis of arbitrary kernels.

---

## R4.1 — MemT native CUDA + live VABP integration

The follow-on R4 implementation is tracked in
[`MATRIX_MEMORY_R4_VABP_MEMT_VALIDATION.md`](MATRIX_MEMORY_R4_VABP_MEMT_VALIDATION.md).

- MemT branch: `integration/gmmr-r4-vabp`.
- GMMR dependency: `research/r4-memt-vabp-r35` at
  `76a91f86d990af3dbdc1a35cea1f6e2a5ef3d3e9`.
- New opt-in: `matrix_memory_vabp=True`, requiring `gmmr_native=True` and
  `gmmr_pipeline=True`.
- Live selection is restricted to the current Layer's Head coordinates;
  it cannot traverse the whole slot descriptor.
- Per-flight TileScratch makes Head reordering independent of the old
  declaration-order scratch phases.
- The single candidate Transaction and final publication boundary are
  unchanged.
- Added a real Qwen MemT checkpoint comparison harness for resident, GMMR
  FIFO and GMMR VABP execution.

**Status: code and acceptance harness added; CPU/CUDA tests not run in this
session.** R4.1 is not GPU-accepted until exact numerical parity, bounded
DevicePool usage, measured H2D reduction under a warm-page pressure pattern,
and rollback under injected failure are recorded.

