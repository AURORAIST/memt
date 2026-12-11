# MemT memory algorithm plug-in specification

## 1. Purpose

Separate memory algorithm choices from:
- SGLang Session/Request/Scheduler/Forward lifecycle;
- MemT WorkerSessions transaction semantics;
- MemT StatePool physical allocation.

The current Qwen and DeepSeek GDN implementations remain the default implementations. The interface must preserve fused kernels.

## 2. Boundaries

### Lifecycle (not pluggable)
Owned by existing MemT code:
- create/close Memory session;
- begin transaction;
- prepare request;
- mark forward-applied receipt;
- fence;
- publish;
- abort;
- allocate/release physical slots.

### Model adapter (model-specific)
Responsible for:
- locating memory injection points;
- preparing model-specific projections;
- adapting hidden-state shapes and dtypes;
- injecting memory output into the native model path;
- declaring which downstream native states depend on Memory.

### Memory strategy (algorithm-specific)
Responsible for:
- state schema;
- read;
- update;
- fusion;
- serialization/checkpoint representation;
- cache identity semantics.

## 3. Proposed interfaces

The following is a target contract, not an existing API.

```python
class MemoryStateSchema:
    def allocate_spec(self, config): ...
    def copy_state(self, src, dst): ...
    def clear_state(self, state): ...
    def export_state(self, state): ...
    def import_state(self, state, snapshot): ...
```

```python
class MemoryReadStrategy:
    def prepare(self, context, projected_inputs): ...
    def execute(self, context, state, metadata): ...
```

```python
class MemoryUpdateStrategy:
    def prepare(self, context, projected_inputs): ...
    def execute(self, context, state, metadata): ...
```

```python
class MemoryFusionStrategy:
    def fuse(self, hidden, memory_output, context): ...
```

```python
class MemoryModelAdapter:
    def bind_layers(self, model): ...
    def project_inputs(self, layer, hidden): ...
    def inject_output(self, layer, hidden, memory_output): ...
    def memory_state_dependencies(self): ...
```

A fused implementation may expose:

```python
class FusedMemoryStrategy:
    def execute_fused(
        self, context, hidden, read_state, write_state, metadata
    ): ...
```

The runtime must not force separate read/update/fusion kernel launches when the implementation has a fused optimized kernel.

## 4. Composition

Read, Update and Fusion are independently configurable only where their state schemas and tensor contracts are compatible.

Configuration must validate compatibility before serving:

```yaml
memory:
  state_schema: gdn_recurrent
  read_strategy: gdn2_read
  update_strategy: gdn2_update
  fusion_strategy: residual_add
  model_adapter: qwen_gdn_adapter
```

A different algorithm could use:

```yaml
memory:
  state_schema: vector_store_state
  read_strategy: topk_retrieval
  update_strategy: incremental_write
  fusion_strategy: cross_attention
  model_adapter: transformer_memory_adapter
```

The second example is illustrative; it is not claimed to be implemented.

## 5. StatePool contract

StatePool receives a schema/allocation specification and owns physical tensors/slots.

It must not know:
- GDN tensor names;
- Qwen/DeepSeek projection layout;
- read algorithm;
- update algorithm;
- fusion algorithm.

The schema must define deterministic:
- allocation shapes/dtypes;
- copy semantics;
- zero/reset semantics;
- export/import semantics;
- per-layer state indexing.

## 6. Transaction safety

Strategies receive authorized read/write state views from the runtime. They do not:
- allocate a session slot;
- free a slot;
- change Published/Candidate ownership;
- call begin/fence/publish/abort;
- decide whether a receipt is APPLIED.

Only MemoryRuntime/WorkerSessions lifecycle code controls these operations.

## 7. Compatibility and performance

- Preserve current `QwenMemoryBlock.packed()` and `DeepSeekMemoryBlock.packed()` behavior.
- Keep fused QKV projection and GDN kernels fused where beneficial.
- Do not require Python dispatch per token.
- Prepare strategy metadata at Forward begin or model-layer binding time.
- Support eager execution first; CUDA Graph compatibility requires stable tensor addresses and shape contracts.
- Reject incompatible state/read/update/fusion combinations at initialization, not during a live request.

## 8. Acceptance criteria

1. Existing GDN output matches baseline numerically.
2. Existing GDN throughput does not regress materially from added Python dispatch.
3. A mock read/update/fusion implementation can run without changing SGLang source.
4. Replacing the read strategy does not modify WorkerSessions.
5. Replacing the update strategy does not modify SessionController or Scheduler.
6. Replacing the model adapter does not modify transaction semantics.
