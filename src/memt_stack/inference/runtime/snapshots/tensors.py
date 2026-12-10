# 层张量读写与形状/有限性校验，兼容最小 fake pool。

"""Layer tensor extraction, writing and validation."""

import torch


def _slot_tensors(pool, slot):
    tensors = {}
    for layer in pool.storage:
        if hasattr(pool, "read_layer"):
            tensor = pool.read_layer(slot, layer)
        else:
            tensor = pool.storage[layer][slot]
        tensors[f"memory.{layer}"] = tensor.detach().cpu().contiguous()
    return tensors


def _write_tensors(pool, slot, tensors, *, owner=None):
    if pool is None:
        return
    if hasattr(pool, "write_layer"):
        for layer in pool.storage:
            tensor = tensors.get(layer)
            if getattr(pool, "state_layout", None) == "paged":
                pool.write_layer(slot, layer, tensor, owner=owner)
            else:
                pool.write_layer(slot, layer, tensor)
        return
    for layer, data in pool.storage.items():
        tensor = tensors.get(layer)
        if tensor is None:
            data[slot].zero_()
        else:
            data[slot].copy_(tensor)


def _validate_tensors(pool, tensors):
    for layer, storage in pool.storage.items():
        tensor = tensors.get(layer)
        if tensor is None:
            continue
        if (
            tensor.dtype != torch.float32
            or tuple(tensor.shape) != tuple(storage.shape[1:])
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("Snapshot requires finite FP32 tensors with exact layer shapes")
