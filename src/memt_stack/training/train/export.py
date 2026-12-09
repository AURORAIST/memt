# ruff: noqa: E402
"""Export explicitly labeled small Qwen adaptations for the native MemT loader."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from memt_stack.inference.models.qwen.config import FIXED_QWEN_MEMORY_CONFIG
from memt_stack.inference.models.qwen2.config import parse_memory_config


def export(base, memory, destination, *, seed=42):
    base, destination = Path(base).resolve(), Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Refusing to overwrite checkpoint: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    backbone = json.loads((base / "config.json").read_text())
    dense35 = backbone.get("model_type") == "qwen3_5"
    if memory is None:
        if dense35:
            from memt_stack.training.vendor.memt_nano_hf.modeling_memt import MemTMemory
            torch.manual_seed(seed)
            text = backbone["text_config"]
            memory = {}
            for index in range(text["num_hidden_layers"]):
                if (index + 1) % text["full_attention_interval"]:
                    continue
                block = MemTMemory(dict(FIXED_QWEN_MEMORY_CONFIG, output_gate_softcap_limit=2.0),
                                   text["hidden_size"], text["num_attention_heads"], text["head_dim"], text["rms_norm_eps"])
                memory.update({f"{index}.{name}": value.detach().contiguous() for name, value in block.state_dict().items()})
        else:
            from memt_stack.training.models.memory import MemoryModel
            model = MemoryModel(seed=seed, base=base)
            memory = model.memory_state_dict()
    elif isinstance(memory, (str, Path)):
        memory = load_file(memory)
    layers = sorted({int(key.split(".", 1)[0]) for key in memory})
    text = backbone["text_config"] if dense35 else backbone
    heads = text["num_attention_heads"]
    prefix = "model.language_model.layers." if dense35 else "model.layers."
    tensors = {prefix + key.split(".", 1)[0] + ".self_attn.memt." + key.split(".", 1)[1]: value.to(torch.bfloat16).contiguous() for key, value in memory.items()}
    save_file(tensors, destination / "memory.safetensors", metadata={"format": "pt"})
    with (destination / "memory.safetensors").open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    config = {"model_type": "memt_qwen2", "architectures": ["MemTQwen2ForCausalLM"],
              "adaptation": "Explicit Qwen2.5-0.5B adaptation using the released MemT memory block; not Nano weights",
              "backbone_configs": backbone, "memt_checkpoint_id": "qwen2-adapted-" + identity[:24],
              "memt": dict(FIXED_QWEN_MEMORY_CONFIG, memory_layers=layers, num_memory_heads=heads, num_kv_heads=heads, chunk_tokens=64, output_gate_softcap_limit=2.0),
              "memt_runtime": {"max_sessions_per_rank": 2, "max_inflight_commits_per_rank": 1, "min_kv_tokens": 256}}
    if dense35:
        config.update(model_type="memt_qwen3_5_dense", architectures=["MemTQwen35DenseForCausalLM"],
                      adaptation="Qwen3.5-0.8B dense backbone adaptation; original MemT runtime and published HF memory, not Nano weights",
                      memt_checkpoint_id="qwen35-dense-adapted-" + identity[:24],
                      memt=dict(FIXED_QWEN_MEMORY_CONFIG, num_memory_heads=heads, num_kv_heads=heads,
                                chunk_tokens=2048, output_gate_softcap_limit=2.0))
        from memt_stack.inference.models.qwen35.config import parse_memory_config as parse_dense
        parse_dense(config)
    else:
        parse_memory_config(config)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    mapping, total = {}, 0
    for shard in sorted(base.glob("*.safetensors")):
        name = "backbone-" + shard.name
        (destination / name).symlink_to(shard)
        with safe_open(shard, framework="pt", device="cpu") as stream:
            for key in stream.keys():
                mapping[key] = name
        total += shard.stat().st_size
    mapping.update({key: "memory.safetensors" for key in tensors})
    total += (destination / "memory.safetensors").stat().st_size
    (destination / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": mapping}, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"):
        if (base / name).is_file():
            (destination / name).symlink_to(base / name)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    export(args.base, args.memory, args.output)
    print(f"Exported explicitly labeled native Qwen adaptation: {args.output}")


if __name__ == "__main__":
    raise SystemExit(main())
