# GMMR × MemT Live Runtime Adapter — R1 Design

**Status:** R1a–R1e code committed; execution validation pending  
**Target:** MemT `main` at `d59a276c130cbe14557b39401d24d91601880eb9`  
**GMMR baseline:** `AURORAIST/gmmr` `main` at `6ace0712a3ed933c084815d19605d331f936a387`  
**Branch:** `integration/gmmr-live-runtime-r1`

---

## 1. Decision

R1 integrates GMMR into MemT's **live recurrent-state execution path**. It is not another checkpoint/snapshot-file adapter.

The existing GMMR `memt_stack.snapshot_store` package already provides durable named tensor snapshots, including a MemT-shaped adapter. That path is for save/load of named snapshots. It does **not** replace or participate in `MemoryRuntime.begin()`, `run_layer()`, `finish()`, `WorkerSessions`, or the per-forward Query/Commit lifecycle.

R1 therefore introduces a separate live backend implementing MemT's existing `MemoryStatePool` / `MemoryStep` contracts.

The required invariant is:

> MemT remains the owner of request/session semantics and the numerical Query/Commit kernels. GMMR becomes the authoritative versioned store for each live state slot. A candidate GMMR Manifest is committed only after the complete MemT forward has succeeded and all declared memory layers have written.

The default MemT `MatrixPoolBridge` path remains unchanged and remains the default.

## 2. Current integration boundary

The current MemT `MemoryRuntime` already has a clean high-level execution seam:

1. `MemoryRuntime.__init__` creates `WorkerSessions` and `MemoryResidencyManager`.
2. It builds a `MemoryContract` containing one logical matrix per layer/head.
3. It constructs `MatrixPoolBridge` and installs it with `pool.install_matrix_delegate()`.
4. `_begin_local()` resolves each request's Published/Candidate state handles, creates the residency lease, starts a `MemoryStep`, and calls `add_reader()` / `add_writer()`.
5. `_execute_matrix()` obtains `MatrixStep.bindings()` and passes them to `MemTMatrixAdapter`.
6. `_finish_on_stream()` checks that all memory layers ran, records completion, commits the matrix step, and only then acknowledges commit receipts through `WorkerSessions.advance()`.
7. `_clear_step()` closes the step and releases the remaining owners.

The intended extension point is therefore the existing `MemoryStatePool` and `MemoryStep` protocols in `runtime/matrix/contract.py`, not a second model runtime and not a rewrite of `WorkerSessions`.

Relevant current files:

- `runtime/execution/executor.py`: `MemoryRuntime` lifecycle and the `MatrixPoolBridge` construction point
- `runtime/matrix/contract.py`: `MemoryStatePool` and `MemoryStep` protocols
- `runtime/matrix/pool.py`: current `MatrixPoolBridge`
- `runtime/matrix/execution.py`: `MatrixStep`, `MatrixBindings`, and `MatrixBatchBindings`
- `runtime/state/paged.py`: `PagedStatePool` and its `matrix_delegate` integration
- `models/common/matrix_adapter.py`: existing reference and native page-table execution paths
- `runtime/session/worker_sessions.py`: Published/Candidate session and receipt semantics

## 3. GMMR capability boundary

The current GMMR 2.0.1 public storage path provides:

- `Runtime.create_matrix(MatrixDescriptor, initial_data)`
- `MemoryHandle.snapshot()`
- `MemoryHandle.read(region, snapshot=...)`
- `MemoryHandle.begin_transaction()`
- `Transaction.read()`, `write()`, `overwrite()`, `commit()`, and `rollback()`
- immutable PageVersion identities and Snapshot-pinned lifetime
- optional durable backing through `StorageConfig`

The current `PageDeviceLease` exposes a published PageVersion as a read-only kernel input. It is **not** a writable candidate-page API. R1 must not cast away that contract or write into a published replica.

Consequently, R1 starts with a correctness-first reference binding:
- GMMR Snapshot/Transaction owns the state version.
- MemT reads a layer into a Torch tensor on the compute device.
- The existing MemT `block.packed()` reference path performs the unchanged Query/Commit math.
- A Commit result is copied back to CPU and staged into the GMMR Transaction.
- The Transaction publishes only after the forward's completion barrier.

This is a deliberate synchronous transfer boundary. It is not a CUDA performance claim. Native page-table kernels and asynchronous transfer overlap are later work.

## 4. State representation

Use **one GMMR MemoryObject per MemT physical state slot**. The slot ID is the key used by the current `PagedStatePool.matrix_delegate` lifecycle; WorkerSessions already decides which slot is Published and which is Candidate.

All layer/head matrices belonging to one slot are flattened into one FP32 logical vector:

\[
N = \sum_{m \in \text{MemT matrices}} \operatorname{numel}(m)
\]

The adapter maintains a deterministic mapping:

`matrix_id -> (flat_start, flat_stop, original_shape)`

A MemT layer/head Region maps to a half-open interval in the flat GMMR matrix. The GMMR page shape is a storage parameter only; it must not change MemT's logical matrix geometry or kernel operation.

Why one MemoryObject per slot:
- one GMMR Manifest CAS publishes every layer/head in that slot together;
- a Query Snapshot pins one coherent state generation;
- the adapter does not need a cross-object GroupTransaction for each layer;
- the mapping follows the existing Published/Candidate physical-slot model.

The adapter must support row-wise region mapping even though the first MemT adapter currently reads/writes whole head matrices. This avoids baking a whole-matrix-only assumption into the storage contract.

## 5. Live backend components

### 5.1 `GMMRMemoryStatePool`

Implement MemT's `MemoryStatePool` protocol:

| Protocol method | GMMR-backed behaviour |
|---|---|
| `create(slot_id)` | Create a zero-initialized GMMR MemoryObject for the flattened state |
| `drop(slot_id)` | Delete that MemoryObject after MemT retires the slot |
| `collect()` | Run GMMR reclamation and surface cleanup errors |
| `set_version(slot_id, version)` | Record MemT's logical content version; keep GMMR Manifest generation separately |
| `write(slot_id, layer, value)` | Stage a layer's head matrices in one GMMR Transaction |
| `copy(source, destination)` | Stream a pinned source Snapshot into a destination Transaction |
| `bundle(slot_id)` | Return the backend's slot binding; no mutable published device pages |
| `step(access, request_id)` | Return a `GMMRMemoryStep` |

Do not silently conflate MemT's `content_version` with GMMR's Manifest `generation`. They are different version domains and need an explicit mapping/diagnostic record.

### 5.2 `GMMRMemoryStep`

Implement MemT's `MemoryStep` protocol.

**Reader**
- `add_reader(slot)` opens one GMMR Snapshot and retains it until step close.
- Every layer read for that request uses that same Snapshot.
- A later publication must not change what the open reader sees.

**Writer**
- `add_writer(source_slot, candidate_slot, plan)` first pins the source Snapshot.
- It opens a Transaction on the candidate slot's GMMR MemoryObject.
- If source and candidate differ (the first Commit of a MemT transaction), copy the source Snapshot into the candidate Transaction before applying writes.
- If source and candidate are the same candidate slot (a later Commit receipt in the same MemT transaction), start from the candidate's current GMMR generation and do not copy the old Published state again.
- Each adapter write maps to the candidate Transaction's flat Region.

**Commit**
- Wait for the MemT completion object before reading back any GPU result.
- Validate that all regions declared by the update plan were written.
- Commit each candidate Transaction.
- Only after successful GMMR commits may `MemoryRuntime` proceed to `WorkerSessions.advance()` and receipt acknowledgement.

**Abort / close**
- Roll back every uncommitted Transaction.
- Close every owned Snapshot.
- Never close a Snapshot owned by another component.
- Preserve the original exception if cleanup also fails; attach cleanup failures as notes or an explicit cleanup report.

The existing `MatrixStep.commit()` is already called from `_finish_on_stream()` before `acknowledge()`. This is the correct place for the GMMR candidate commit barrier.

## 6. Required MemT integration changes

### 6.1 Keep the numerical path unchanged

The current `MemTMatrixAdapter._execute_reference()` reads internal `MatrixRuntime` page views directly. Add a narrow binding capability:

- If a binding exposes `read(region, device=...)`, use it to read the logical matrix.
- Otherwise retain the current `segments.pages._view(...)` path.
- Continue calling the existing `block.packed(..., commit=..., write_states=...)`.
- Continue writing the returned final state through `writer.write(region, final)`.

The GMMR binding advertises `reference_only = True`. `MemTMatrixAdapter.execute()` must route this binding to `_execute_reference()` even when the model has optimized `packed_query_pages` methods. Do not pass GMMR's immutable PageDeviceLease as a writable output page.

### 6.2 Avoid allocating a second MemT PagePool

The current `PagedStatePool` assumes a matrix delegate still returns MemT `PagePool` page leases; its validation, pinning, transfer, and page-table methods reach into `page_pools`.

If GMMR is the authoritative state store, leaving those physical PagePools allocated but unused would create a second full state allocation and defeat the memory-management goal.

Add an explicit opt-in external-storage mode to `PagedStatePool`:
- keep the existing logical slot allocator and generation checks;
- skip native per-layer PagePool allocation;
- delegate slot create/drop/version/validation to the installed external backend;
- keep `storage` geometry/device metadata available to `MemoryRuntime`;
- reject native page-table access when the backend only supports reference bindings;
- preserve the current behaviour exactly when external-storage mode is disabled.

The GMMR backend must not be installed into a normal `PagedStatePool` that has already allocated native PagePools. Fail early on an incompatible configuration rather than silently maintaining two copies.

### 6.3 Optional MemoryRuntime selection

Add an explicit constructor option (or a small backend factory) to `MemoryRuntime`:

- default: existing `MatrixPoolBridge`, unchanged;
- opt-in: `GMMRMemoryStatePool` backed by a caller-supplied GMMR Runtime.

The MemT runtime should own the adapter and its slot mappings. Runtime ownership must be explicit: if the GMMR Runtime is supplied by the caller, MemT must not close it implicitly. A helper that opens a dedicated GMMR Runtime may own and close it.

For R1, reject combinations that are not yet supported:
- MemT Host-backed tiled execution;
- `MEMT_TILED_WINDOW_BYTES > 0`;
- native page-table bindings;
- a second MemT HostStatePool layered on top of the GMMR backing store.

### 6.4 R1a implementation checkpoint

The R1a branch now adds an opt-in `external_storage=True` mode to `PagedStatePool`:

- It preserves MemT's fixed-capacity slot allocator, generation checks, pins, and transfer-owner guards.
- It returns logical `PageLayer` geometry descriptors but allocates no MemT `PagePool` objects; reported MemT page-pool bytes are zero.
- `install_external_backend()` must run before the first slot allocation and validates the backend lifecycle surface.
- Slot create/drop, version updates, writes, copies, and collection are delegated to the external backend.
- Native page views, direct layer reads, and GPU page-table access fail closed in this mode.
- `MemoryRuntime` explicitly rejects this mode until the live execution backend is wired, preventing an accidental construction of `MatrixPoolBridge` over an empty page-pool set.
- Ten focused fake-backend tests were added in `tests/state/test_state_external_storage.py`.
- The focused validation command is `cd inference && python -m pytest tests/state/test_state_external_storage.py -q`, followed by the existing state/residency/matrix suites.
- No GitHub Actions run or commit status was reported for this branch, so these tests are committed but **not yet verified as passing**.

This is an intentionally incomplete seam, not a claim that MemT can already execute with external storage. In particular, `StateRecord` and `MemoryResidencyManager` still describe/admit the current slot as a latest GPU copy. R1b/R1d must replace that assumption with an explicit external-state binding and must not route GMMR-backed states through GPU LRU migration or native page-table execution.

## 7. Correctness and visibility rules

The visibility sequence for one successful Commit is:

1. WorkerSessions has already created/selected the Candidate slot.
2. GMMRMemoryStep pins the source generation and opens the candidate Transaction.
3. MemT executes every declared memory layer using the existing numerical path.
4. Every layer writes its candidate region.
5. `_finish_on_stream()` validates that all layers ran and records completion.
6. GMMRMemoryStep commits the candidate Transaction.
7. WorkerSessions validates/advances the receipt.
8. WorkerSessions publishes the Candidate slot as the new Published state when the transaction's receipt policy says it is complete.
9. The old Published slot is retired; its GMMR object is dropped only after no step/Snapshot still owns it.

On any failure before step 6:
- GMMR Transaction rolls back;
- the old Published Manifest remains unchanged;
- WorkerSessions does not acknowledge the failed receipt;
- candidate state is retired through the existing reclaimer path.

If a GMMR candidate commit succeeds but a later WorkerSessions publication step fails, the committed GMMR object is still only the Candidate slot. It must never be discoverable as the session's Published state; the normal Candidate retirement path drops it.

For multiple Commit forwards within one MemT transaction, each successful forward may commit a new GMMR generation on the same Candidate slot. The session's Published slot remains unchanged until WorkerSessions completes the transaction.

## 8. R1 acceptance criteria

CPU/reference-path integration must establish all of the following before enabling any GPU-native path:

1. Query reads one pinned GMMR Snapshot across all layers.
2. Publishing a new candidate does not change an already-open Query Snapshot.
3. A first Commit copies the Published state into the Candidate Transaction exactly once.
4. Subsequent Commit forwards accumulate from the Candidate's latest generation.
5. No GMMR Manifest is published when a layer is skipped or the model forward fails.
6. A failed GMMR commit prevents WorkerSessions receipt acknowledgement.
7. Candidate retirement drops the corresponding GMMR object; Published state remains readable.
8. Clone, reset, session close, and runtime close release all GMMR handles/Snapshots/Transactions.
9. Multi-rank failure does not make a local Candidate discoverable as Published.
10. The default `MatrixPoolBridge` path and existing MemT numerical outputs remain unchanged.

The first numerical conformance test should compare the GMMR-backed reference binding against the existing MemT reference path on identical inputs and state, using exact equality where the same operation/order/dtype is preserved. Do not add performance claims to R1.

## 9. Implementation sequence

**R1a — External slot storage contract**
- Add the opt-in external-storage mode to `PagedStatePool`.
- Add slot lifecycle/version delegation without allocating MemT PagePools.
- Add a minimal backend conformance test.

**R1b — Decouple logical StateRecord lifecycle from GPU residency**
- Add an explicit external slot binding to `StateRecord`; do not pretend a GMMR object is a GPU-resident copy.
- Update `StateStorage`, `StateRegistry`, and `StateReclaimer` so create/clone/reset/release operate on external slots with the same generation and retryable-cleanup guarantees.
- Keep `gpu_slot` and `host_slot` semantics unchanged for the existing backends.
- Bypass `MemoryResidencyManager` for external states; GMMR Snapshot pins and step ownership become the payload-lifetime authority.
- Add lifecycle tests before introducing GMMR transactions.

**R1c — GMMR slot store and step**
- Implement flattened layer/head mapping.
- Implement GMMR MemoryObject lifecycle, Snapshot readers, candidate Transactions, region reads/writes, and deterministic cleanup.
- Add focused unit tests for Snapshot pinning, copy-on-first-Commit, multiple candidate generations, and abort.

**R1d — MemT adapter binding**
- Add `reference_only` binding support to `MemTMatrixAdapter`.
- Preserve the existing `block.packed()` computation and all output semantics.

**R1e — MemoryRuntime opt-in**
- Inject the GMMR backend at the current `MatrixPoolBridge` construction point.
- Keep the existing path as the default.
- Add one end-to-end CPU MemoryRuntime test with WorkerSessions and receipt publication.

**R2 — Writable device candidate pages**
- Design only after R1 correctness is established.
- Use GMMR-owned writable candidate buffers or a documented scratch/output mechanism.
- Preserve PageVersion immutability and track CUDA stream completion before Transaction publication.
- Only then consider native `packed_query_pages` and asynchronous transfer overlap.

## 10. Non-goals

R1 does not:
- replace or modify MemT's Query/Commit mathematics;
- change SGLang's model registration or request protocol;
- use `memt_stack.snapshot_store.TensorSnapshotStore` as the live state engine;
- expose mutable views of published GMMR PageVersions;
- implement a second scheduler or cache manager;
- claim CUDA speedup;
- enable VABP reordering inside a live recurrent transaction.

VABP should be connected only after the live adapter has stable version and dependency semantics. Its first task descriptors should be generated from real MemT Query/Commit operations, not guessed from layer names.


## R1b implementation checkpoint

- StateRecord now has external_slot and external_version, separate from the GPU/Host copy fields. The external slot reuses the generation token type of the existing allocator, but carries no device-residency guarantee.
- External writes have a distinct EXTERNAL_WRITE token, validated against the captured external lease and version. A failed acknowledgement poisons the candidate rather than advertising a new confirmed version.
- StateStorage and StateRegistry support lazy materialization, external destinations, clone, reset, confirmation and release. StateReclaimer retains ownership on failure and respects slot pins.
- Native GPU residency admission explicitly rejects external pools. MemoryRuntime remains disabled for external storage until R1e; backend-specific admission and live snapshot bindings are not implemented yet.
- External backend administrative calls must complete synchronously. Collection is separate from releasing a logical pin or transfer owner. A backend must retain ownership on failed drop.
- R1a fake-backend test defects (extra tensor dimension and incorrect mock retry) were corrected; five focused registry tests were added. No executed test result is claimed.

Validation command (from inference, with dependencies installed):
```bash
python -m pytest tests/state/test_state_external_storage.py tests/state/test_state_external_registry.py -q
```

Remaining: actual GMMR slot store, atomic backend reset/step transactions, backend version verification, snapshot import/export compatibility, external admission, and model reference bindings. The existing external version tag is a MemT-side acknowledgement, not proof of GMMR manifest publication.


## R1c implementation checkpoint

The real opt-in backend is `memt_stack.inference.runtime.matrix.matrix_memory_backend.GMMRMemoryStatePool`. Each slot maps to one GMMR MemoryObject, with explicit head offsets and correct rectangular region mapping. It uses public Runtime/MemoryHandle/Snapshot/Transaction operations (including page iteration), not a duplicate payload cache. The same-slot writer binds the pinned source generation; a cross-slot partial update streams the source into the candidate before writes, while a full overwrite avoids the copy. Commit validates declared write coverage and fences a supplied completion before publication. Snapshot ownership prevents slot deletion; the MemT content tag and GMMR manifest identity are separately checked. Reset through PagedStatePool uses the backend's single transaction zero method.

R1c intentionally supports CPU FP32 reference tensors, fixed geometry, synchronous control operations and at most one writer per step; no TILED, CUDA-native path, tenant admission or VABP reorder. Reference tensor materialization is outside the GMMR managed resource budget. The caller owns Runtime lifetime and must not mutate its slot roots directly. Candidate root publication is not WorkerSessions publication; R1d/R1e must wire the existing receipt barrier. MemoryRuntime still rejects external mode. Administrative checkpoint read/export is not enabled.

Real-GMMR integration tests are in `tests/matrix/test_matrix_memory_backend.py`; they require GMMR 2.0.1 at the baseline above. Run with the installed GMMR package, from MemT inference:

```bash
python -m pytest tests/matrix/test_matrix_memory_backend.py tests/state/test_state_external_registry.py tests/state/test_state_external_storage.py -q
```

These tests have been added but no execution result has been obtained. The local sandbox cannot resolve github.com and neither project is installed; GitHub branch CI was not available during the implementation.


## R1d implementation checkpoint

MemTMatrixAdapter explicitly dispatches external reference bindings before
native page-table selection. The adapter assembles one layer's FP32 heads
from pinned GMMR readers, calls the unchanged block.packed with the same
source as read_states and write_states, and stages the resulting head
tensors in the existing transaction. Query never stages output state.
The backend validates that a candidate writer is paired with its own
pinned source. A failed layer invalidates the step even if earlier layers
already completed their writes.

CPU reference bindings support contract tests with a CPU-capable block.
Real Qwen/DeepSeek packed entry points require CUDA BF16 hidden states;
the opt-in adapter therefore supports synchronous CPU-to-CUDA head copies
and CUDA-to-CPU candidate copies. This is not the bounded native-GPU path:
layer tensors and kernel workspace are outside GMMR DevicePool.
No native page pointers, tiled execution, or changes to the original
packed kernels are introduced. MemoryRuntime admission remains disabled
for the external backend pending R1e.

Validation status: source changes committed, execution not yet verified.

Focused R1d tests: `tests/matrix/test_matrix_memory_adapter.py` uses the real GMMR
Runtime with a deterministic packed algebra fixture, not the Qwen/DeepSeek
model itself. Includes padded query, full multi-layer candidate commit,
optional CUDA staging, failure after full coverage, and source/duplicate
writer guards. Existing native adapter regression remains applicable.

```bash
cd inference
python -m pytest tests/matrix/test_matrix_memory_adapter.py tests/matrix/test_matrix_memory_backend.py tests/matrix/test_native_adapter.py -q
```

No execution result is claimed. A fresh sandbox probe confirmed torch and
pytest available but gmmr and memt_stack.inference absent; git ls-remote fails DNS.
R1e must wire external admission and the WorkerSessions receipt lifecycle
before this path can be used by MemoryRuntime.


## R1e implementation checkpoint

Opt in directly through `PagedStatePool(..., external_storage=True)` and
`MemoryRuntime(pool, gmmr_runtime=runtime, gmmr_page_bytes=...)`. Native
construction remains the default. The GMMR Runtime is caller-owned.
ExternalStateAdmission uses logical allocator pins, not GPU migration or
LRU. The existing prepared bindings, per-layer execution and WorkerSessions
receipt/publication semantics are reused. The forward commit publishes only
the candidate root, then confirms the MemT receipt. Session Publish remains
a separate control operation.

R1e supports eager single-rank execution, at most one commit sample per
forward, and no native Host pool, transfer engine, tenancy, graph capture
or TILED execution. Checkpoint import/export through native StateSnapshot
is explicitly rejected. SGLang server factory/CLI wiring is not part of
this direct constructor integration. The synchronous reference path does
not enforce an end-to-end HBM bound.

Cleanup fences the forward before closing transaction/snapshot bindings
and releasing logical pins. If cleanup fails, the step remains blocked;
finish(False) retries cleanup only, never the commit. A failed candidate
must be aborted through WorkerSessions. The test fixture uses CPU reference
Compute, not real model weights or CUDA kernels.

```bash
cd inference
python -m pytest tests/matrix/test_matrix_memory_backend.py tests/matrix/test_matrix_memory_adapter.py tests/state/test_state_external_registry.py tests/state/test_state_external_storage.py tests/state/test_matrix_memory_forward.py -q
```

The sandbox has torch and pytest, but neither gmmr nor memt_stack.inference installed;
git ls-remote fails DNS. No local execution or branch CI result is claimed.
R2 must first establish a managed writable device candidate and a legal
tile decomposition for real packed kernels, not just increase the reference
path's layer allocation.
