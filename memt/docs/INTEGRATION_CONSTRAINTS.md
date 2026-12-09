# Integration constraints

This document records the implementation boundaries enforced by
`memt_stack.inference/validation.py` and the model registry. They describe how the
serving stack is wired, not which configurations were benchmark-qualified.

## Supported checkpoint families

A checkpoint is identified by the top-level `model_type` in `config.json`.

| Family | `model_type` | `architectures` | Configuration class | Model class |
| --- | --- | --- | --- | --- |
| MemT-1.0-Nano | `memt_qwen3_5_moe` | `["MemTQwen3_5MoeForCausalLM"]` | `MemTQwen3_5MoeConfig` | `MemTQwen3_5MoeForCausalLM` |
| MemT-1.0-Flash | `memt_deepseek_v4` | `["MemTDeepseekV4ForCausalLM"]` | `MemTDeepseekV4Config` | `MemTDeepseekV4ForCausalLM` |
| MemT-1.0-Pro | `memt_nemotron_h` | `["MemTNemotronHForCausalLM"]` | `MemTNemotronHConfig` | `MemTNemotronHForCausalLM` |
| Adapted Qwen2 | `memt_qwen2` | `["MemTQwen2ForCausalLM"]` | `MemTQwen2Config` | `MemTQwen2ForCausalLM` |
| Adapted dense Qwen3.5 | `memt_qwen3_5_dense` | `["MemTQwen35DenseForCausalLM"]` | `MemTQwen35DenseConfig` | `MemTQwen35DenseForCausalLM` |

The adapted Qwen checkpoints are explicitly labeled development adaptations;
they are not released MemT-1.0 models. Their memory mathematics and snapshot
protocol are shared with the released families.

## Server arguments

All families require the values in `REQUIRED_SERVER_VALUES`:

- radix cache disabled, PP1, attention CP1, DCP1, one tokenizer worker, one node
- no quantization, no speculative algorithm, no disaggregation, no gRPC
- `dtype` in `{auto, bfloat16}`, `load_format` in `{auto, safetensors}`,
  `model_config_parser` in `{auto, hf}`, `model_impl` in `{auto, sglang}`
- every flag in `DISALLOWED_SERVER_FLAGS` off, including `trust_remote_code`,
  `--config` merging, request header overrides and the experimental execution
  modes listed in `validation.py`

Family-specific values come from `MODEL_SERVER_VALUES`:

| Family | DP attention | TP / DP | KV dtype | Mamba SSM dtype |
| --- | --- | --- | --- | --- |
| MemT-1.0-Nano | off | any | auto / bfloat16 | config-driven |
| MemT-1.0-Flash | on, `tp_size == dp_size` | attention TP1 | auto / fp8_e4m3 | config-driven |
| MemT-1.0-Pro | off | any | auto / bfloat16 | float32 |
| Adapted Qwen2 | off | TP1 / DP1 | auto / bfloat16 | config-driven |
| Adapted dense Qwen3.5 | off | TP1 / DP1 | auto / bfloat16 | float32 |

`max_prefill_tokens` must be at least the checkpoint's `memt.chunk_tokens`.
The launcher supplies `--mamba-ssm-dtype float32` for Pro and dense Qwen3.5
when the flag is omitted.

## Hybrid GDN KV storage

Nano and dense Qwen3.5 use a hybrid KV pool with separate full-attention and
mamba storage. The session KV copy operates on one flat, per-token layer table,
so it treats hybrid pools as not round-trippable: eviction writes the memory
snapshot but no KV copy, and a restored session starts with an empty native KV
and is re-prefilled. Memory restore is unaffected. Full-attention families
(Qwen2, Flash, Pro) keep the memory+KV restore path.

## Adding a family

A new family needs all of the following, in dependency order:

1. `models/<family>/config.py`: parse and validate `backbone_configs` and
   `memt`, and return the shared `QwenMemoryConfig` (or the architecture's
   equivalent).
2. `models/<family>/hf_config.py`: register the `model_type` with
   `AutoConfig` and rewrite `architectures` to the registered MemT class.
3. `models/<family>/model.py`: load native backbone weights, memory tensors and
   the LM head, then install the memory hooks.
4. `models/<family>_native.py`: expose `EntryClass` so SGLang's external model
   package discovers the class by name.
5. `models/common/hf_config.py` and `models/common/loader.py`: map
   `model_type` to the serving family and architecture.
6. `launch.py`: register the config class in `bootstrap()` and add the family's
   memory encoding to the launch identity. The architecture override itself is
   derived from `MEMT_ARCHITECTURES`.
7. `models/common/snapshot_identity.py`: define the snapshot codec used by the
   HF client.
8. `client/chat_format.py`: accept the family and select its chat format and
   codec.
9. `validation.py`: add the family's `MODEL_SERVER_VALUES` entry and the
   `parse_memory_config` branch.
10. `tests/`: cover the registry mapping, memory geometry, snapshot identity,
    launch override, and SGLang class resolution.
