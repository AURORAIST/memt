# Published MemT HF reference

`memt_nano_hf/modeling_memt.py` and `configuration_memt.py` are unchanged files from:

https://huggingface.co/MemTensor/MemT-1.0-Nano/tree/4c08f5aa0a07972ea9c5525fafdcd2af05a326d0

The source model repository declares Apache-2.0. Its revision and file SHA-256 values are recorded in `memt_nano_hf/source.json` and checked by the workflow tests.

The dense Qwen3.5 trainer imports `MemTMemory` directly from this source. It does not instantiate the source's Nano/MoE language model. Dense-backbone loading, supervised CE training and experiment orchestration are local adaptations; the source memory forward and initialization remain unchanged.

Native inference uses the MemT repository's original Qwen memory implementation, loader, hooks and forward path, with a separate dense-backbone constructor. Full-history snapshot comparisons validate consistency between these two published implementations.
