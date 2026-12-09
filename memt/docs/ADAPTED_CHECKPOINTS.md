# Adapted checkpoints

`MemT-Qwen2-0.5B-Initial` and `MemT-Qwen3.5-0.8B-Initial` are development
adaptations: they let the MemT runtime run on a public Qwen checkpoint. They are
not released MemT-1.0 models. The adaptation does not modify transformer
weights — those keep their original names and values — it adds a MemT memory
block and the config fields the launcher validates.

## On-disk layout

| file | content |
| --- | --- |
| `backbone-model.safetensors` | base weights under their original names, byte-identical to the base checkpoint |
| `memory.safetensors` | the MemT block: `model.layers.<L>.self_attn.memt.*` for every layer in `memt.memory_layers` |
| `config.json` | `model_type`, `architectures`, `memt`, `memt_runtime`, optional `memt_checkpoint_id` and `adaptation`; `backbone_configs` is the base `config.json` verbatim |
| `model.safetensors.index.json` | `weight_map` routing backbone names to `backbone-model.safetensors` and memory names to `memory.safetensors`; `metadata.total_size` is the sum of tensor payload bytes |
| tokenizer files, `generation_config.json`, `LICENSE` | copied from the base checkpoint |

For the Qwen2-0.5B adaptation that is 290 backbone tensors plus 12 memory
tensors on layers 15 and 23 (`chunk_tokens` 64).

## Provenance of the memory block

The memory block is trained. This repository cannot synthesize it, and a
randomly initialized block will not reproduce any published number. Supply
tensors from a released MemT checkpoint or your own training run that matches
the backbone geometry:

- `memt.memory_layers` must equal the set of layers present in the block (the
  tool rejects a mismatch);
- hidden size, head count and dtype must match the base model;
- names must already be `model.layers.<L>.self_attn.memt.*`.

`memt_checkpoint_id` is metadata: the loader validates only that it is a
non-empty string when present. Set it to a stable identity so snapshots and logs
can tell two adaptations apart.

## Build

A base checkpoint must be a single-file `model.safetensors`; merge shards first.
The config template supplies the family fields (`model_type`, `architectures`,
`memt`, `memt_runtime`, `adaptation`); `backbone_configs` is filled from the
base checkpoint, not from the template.

```bash
cd inference
PYTHONPATH=$PWD python -m tools.adapt_qwen_checkpoint \
  --base /models/Qwen2.5-0.5B-Instruct \
  --memory /models/memt-memory.safetensors \
  --config /models/adapted-config.json \
  --output /models/MemT-Qwen2-0.5B-Adapted \
  --checkpoint-id qwen2-adapted-<hash>
```

The tool copies non-weight files (including the base `LICENSE`, which must stay
with redistributed derivatives), writes `config.json` and the index, and rejects
a memory block whose layer set does not match the template.

## Validation

The assembler is checked by round-tripping an existing adaptation: with the base
weights, its memory file and its config template it reproduces the same
`config.json` and the same `weight_map`. Runtime checks are separate: the
adaptation is usable when `python -m memt_stack.inference.launch` starts it and
`python -m tools.experiments.verify` passes against it.
