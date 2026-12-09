"""Assemble an adapted MemT Qwen checkpoint from a base HF checkpoint.

The adaptation keeps the base transformer weights unchanged and adds a MemT
memory block, which is *trained* and must come from an existing MemT checkpoint
or training run. This tool does not synthesize those weights; it lays out a
base model, a memory block and a config template in the on-disk format the
launcher expects, and validates the geometry:

    <output>/config.json                  model_type/architectures/memt/backbone_configs
    <output>/backbone-model.safetensors   base weights, names unchanged
    <output>/memory.safetensors           model.layers.<L>.self_attn.memt.* tensors
    <output>/model.safetensors.index.json maps both files
    <output>/tokenizer*                   copied from the base checkpoint

See docs/ADAPTED_CHECKPOINTS.md for the format and the provenance requirement.

Usage:
    PYTHONPATH=$PWD python -m tools.adapt_qwen_checkpoint \
        --base /models/Qwen2.5-0.5B-Instruct \
        --memory /models/memt-memory.safetensors \
        --config /models/adapted-config.json \
        --output /models/MemT-Qwen2-0.5B-Adapted \
        --checkpoint-id qwen2-adapted-<hash>
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from safetensors import safe_open

WEIGHT_SUFFIXES = (".safetensors", ".bin")
MEMORY_KEY = re.compile(r"^model\.layers\.(\d+)\.self_attn\.memt\.")


def _fail(message):
    raise SystemExit(f"adapt_qwen_checkpoint: {message}")


def _tensor_names(path):
    with safe_open(path, framework="pt") as handle:
        return set(handle.keys())


def _tensor_bytes(path):
    """Tensor payload bytes from the safetensors header (no tensor load)."""
    with open(path, "rb") as stream:
        header_len = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_len))
    return sum(
        end - start
        for name, entry in header.items()
        if name != "__metadata__"
        for start, end in (entry["data_offsets"],)
    )


def _read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        _fail(f"cannot read {path}: {error}")


def _backbone_file(base):
    """The single base weight file; sharded checkpoints must be merged first."""
    candidates = [base / "model.safetensors", base / "pytorch_model.bin"]
    present = [path for path in candidates if path.is_file()]
    if not present:
        if (base / "model.safetensors.index.json").is_file():
            _fail("sharded checkpoints are unsupported; merge them first")
        _fail(f"no model.safetensors in {base}")
    return present[0]


def assemble(base, memory, config_path, output, checkpoint_id=None, force=False):
    base, memory, output = Path(base), Path(memory), Path(output)
    if output.exists() and any(output.iterdir()):
        if not force:
            _fail(f"{output} is not empty; pass --force to overwrite")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    base_config = _read_json(base / "config.json")
    template = _read_json(config_path)
    for key in ("model_type", "architectures", "memt"):
        if key not in template:
            _fail(f"config template is missing {key!r}")
    layers = template["memt"].get("memory_layers")
    if not layers:
        _fail("config template has no memt.memory_layers")

    weights = _backbone_file(base)
    backbone_names = _tensor_names(weights)
    memory_names = _tensor_names(memory)
    found = set()
    for name in memory_names:
        match = MEMORY_KEY.match(name)
        if match is None:
            _fail(f"memory tensor {name!r} is not model.layers.<L>.self_attn.memt.*")
        found.add(int(match.group(1)))
    if found != set(layers):
        _fail(f"memory block covers layers {sorted(found)}, config wants {layers}")

    for path in sorted(base.iterdir()):
        if path.name == "config.json" or path.name.startswith("README"):
            continue
        if path.suffix in WEIGHT_SUFFIXES or path.name.endswith(".index.json"):
            continue
        if path.is_file():
            shutil.copy2(path, output / path.name)

    shutil.copy2(weights, output / "backbone-model.safetensors")
    shutil.copy2(memory, output / "memory.safetensors")

    config = {
        "model_type": template["model_type"],
        "architectures": template["architectures"],
        "backbone_configs": base_config,
        "memt": template["memt"],
        "memt_runtime": template.get("memt_runtime", {}),
        "adaptation": template.get(
            "adaptation", "Explicit adaptation using an existing MemT memory block"
        ),
    }
    if checkpoint_id:
        config["memt_checkpoint_id"] = checkpoint_id
    elif template.get("memt_checkpoint_id"):
        config["memt_checkpoint_id"] = template["memt_checkpoint_id"]
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    weight_map = {name: "backbone-model.safetensors" for name in backbone_names}
    weight_map.update({name: "memory.safetensors" for name in memory_names})
    total = _tensor_bytes(output / "backbone-model.safetensors") + _tensor_bytes(
        output / "memory.safetensors"
    )
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (output / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )
    return {
        "output": str(output),
        "backbone_tensors": len(backbone_names),
        "memory_tensors": len(memory_names),
        "total_size": total,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="base HF checkpoint directory")
    parser.add_argument("--memory", required=True, help="memory block .safetensors")
    parser.add_argument(
        "--config", required=True, help="config template with memt/model_type fields"
    )
    parser.add_argument("--output", required=True, help="output checkpoint directory")
    parser.add_argument("--checkpoint-id", help="stable identity stored in config.json")
    parser.add_argument(
        "--force", action="store_true", help="overwrite a non-empty dir"
    )
    args = parser.parse_args(argv)

    result = assemble(
        args.base,
        args.memory,
        args.config,
        args.output,
        checkpoint_id=args.checkpoint_id,
        force=args.force,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
