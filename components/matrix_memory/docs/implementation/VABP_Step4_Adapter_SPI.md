# VABP Step 4 — Adapter SPI Integration

**Status:** Implemented on `research/vabp-runtime-integration`  
**Scope:** Execute adapter-declared map/reduce operators through the VABP batch path.

## 1. Task construction

A task can still use a low-level GMMR StreamingOperation/reducer. It can now also be created from an opened adapter MemoryContract:

```python
task = TaskSpec.from_adapter(
    task_id="update-memory",
    contract=memory_contract,
    operator_name="reference.affine",
    sources=(memory_handle,),
    destination=memory_handle,
)
```

The contract resolves an `OperatorDescriptor`. The descriptor's factory creates a fresh operator instance when the task executes.

## 2. Contract checks

Before planning or executing tasks, VABP validates:
- the adapter exposes exactly one operator with the requested name;
- operator kind and input count match the TaskSpec;
- each source/destination is described by the contract;
- adapter dtype and shape match the actual GMMR MemoryObject;
- the current GMMR Page shape is among the adapter's supported candidates;
- a destination declares `overwrite` support.

The adapter is not allowed to silently reinterpret a MemoryObject with an incompatible shape, dtype, or Page layout.

## 3. Decomposition and resource profile

At task admission/execution, VABP consults the operator descriptor:
- `decomposition.tile_shape(memory_descriptor, runtime.budget)` chooses the proposed Tile shape;
- the initial executor requires that shape to equal the MemoryObject's logical Page shape;
- `resource.max_tile_bytes` is checked against the aggregate input/output Tile payload;
- `resource.workspace_bytes(tile_shape)` is attached to the concrete operator and included in GMMR's existing AccessPlan;
- `decomposition.dependencies(tile)` is passed through to GMMR's dependency validation and execution path.

The VABP executor does not implement a second Tile engine. GMMR still validates dependency closure, acquires leases, executes the operator, and commits output.

## 4. Dependency semantics

Adapter-declared dependencies are evaluated per Tile. Empty dependency sets use the ordinary `process_tile` handler; non-empty sets use the dependency-aware handler and GMMR's existing Region validation.

The initial serial batch path supports the existing snapshot-input dependency mode. A `previous-output` policy that requires a two-slot overlap pipeline is rejected by the existing GMMR AccessPlan validation rather than silently run with different semantics.

## 5. Current boundary

Supported:
- adapter-declared `map` and `reduce`;
- factory-created operators;
- shape/dtype/Page compatibility validation;
- Page-aligned decomposition;
- declared workspace and dependency metadata;
- raw GMMR operations remain supported.

Not yet supported:
- adapter `update` operators;
- sub-Page adapter Tiles in VABP;
- previous-output dependencies requiring overlapped execution;
- automatic enforcement of `NumericalPolicy` at every batch task (the policy remains available to the adapter conformance layer).

## 6. Focused validation

Added an end-to-end ReferenceAdapter task that performs an affine update followed by a dependent reduction. It verifies that the adapter factory, MemoryDescriptor, decomposition policy, resource profile, GMMR transaction, and post-commit Snapshot all participate in one batch.

Repository CI on Ubuntu and Windows, Python 3.10–3.13, passed the 345-test suite with 2 environment-dependent skips. Lint, build, documentation, and smoke checks also passed.

## 7. Follow-on

The whole-batch AccessPlan preflight is implemented in [VABP Step 5](VABP_Step5_AccessPlan_Preflight.md). The next improvement is to use each admitted AccessPlan's Tile sequence to refine the transfer-cost model and account for residency capacity pressure and eviction. Do not add a new allocator or cache.
