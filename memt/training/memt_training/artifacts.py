"""Filesystem artifacts and checkpoint validation, independent of orchestration."""
import hashlib
import json
from pathlib import Path

NATIVE_TYPES = {"memt_qwen3_5_moe", "memt_deepseek_v4", "memt_nemotron_h", "memt_qwen2", "memt_qwen3_5_dense"}


class Blocked(RuntimeError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def native_checkpoint(path):
    if not path:
        raise Blocked("未配置可由原生 MemT 服务加载的 initial_checkpoint")
    path = Path(path)
    config = path / "config.json"
    if not config.is_file():
        raise Blocked(f"缺少 checkpoint 配置：{config}")
    fields = read_json(config)
    if fields.get("model_type") not in NATIVE_TYPES:
        raise Blocked(f"原生服务不支持该 checkpoint 类型：{fields.get('model_type')}; 不会自动替换模型或接口")
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise Blocked(f"缺少 checkpoint 权重：{path}")
    return {"path": str(path.resolve()), "model_type": fields["model_type"],
            "config_sha256": sha256(config), "weight_bytes": sum(item.stat().st_size for item in weights)}


def checkpoint_digest(path):
    return {item.name: sha256(item) for item in sorted(Path(path).glob("*.safetensors"))} | {"config.json": sha256(Path(path) / "config.json")}
