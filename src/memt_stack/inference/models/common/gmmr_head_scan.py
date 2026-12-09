"""Prepared one-head native recurrence into caller-owned device storage.

No state tensor, snapshot tensor, or address table is allocated here.
Projection, WY preparation, chunk metadata and residual computation are
separate caller-owned phases, outside this primitive's managed pool bound.
"""

from dataclasses import dataclass

import torch

try:
    import triton
except ModuleNotFoundError:  # Windows/CPU: importable for patching, kernels unused
    triton = None


@dataclass(frozen=True)
class PreparedHead:
    """Trusted operands from the existing writer preparation.

    Inputs are contiguous [1,T,1,D] tensors on the execution device.
    plan must be produced by the model's existing chunk-plan builder for the
    same single sample, and its metadata must remain immutable.
    """
    family: str
    plan: object
    decay: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    write: torch.Tensor
    inverse: torch.Tensor | None = None


def _require_tensor(value, shape, device, dtypes):
    if (
        not isinstance(value, torch.Tensor)
        or tuple(value.shape) != tuple(shape)
        or value.device != device
        or value.dtype not in dtypes
        or not value.is_contiguous()
    ):
        raise ValueError(f"Invalid prepared tensor; expected contiguous {shape} on {device}")


def launch_prepared_head(prepared, source, destination):
    """Launch the original state recurrence with separate dense h0/ht pointers.

    PreparedHead is a trusted internal adapter contract, not an arbitrary
    user-supplied pointer or chunk-index API. All work must be ordered on the
    current CUDA stream. The GMMR executor owns fencing and publication.
    """
    if not isinstance(prepared, PreparedHead):
        raise TypeError("Expected PreparedHead")
    if prepared.family not in ("qwen", "deepseek"):
        raise ValueError("Unsupported memory family")
    if triton is None:
        raise RuntimeError("Native head scan requires the Triton runtime (Linux/CUDA)")
    if not isinstance(source, torch.Tensor) or source.ndim != 2 or source.device.type != "cuda":
        raise ValueError("Native head scan requires a CUDA matrix")
    K, V = source.shape
    device = source.device
    if min(K, V) <= 0:
        raise ValueError("Head must be nonempty")
    _require_tensor(source, (K, V), device, (torch.float32,))
    _require_tensor(destination, (K, V), device, (torch.float32,))
    start, end = source.data_ptr(), source.data_ptr() + source.numel() * source.element_size()
    dst = destination.data_ptr()
    if start < dst + destination.numel() * destination.element_size() and dst < end:
        raise ValueError("Candidate must not overlap the published input")
    plan = prepared.plan
    T, BT = plan.total_tokens, plan.wy_tile_tokens
    if plan.num_sample != 1 or T <= 0 or BT <= 0 or BT & (BT - 1) or plan.num_chunk <= 0:
        raise ValueError("Expected a nonempty single-sample chunk plan")
    fp = (torch.bfloat16, torch.float32, torch.float16)
    _require_tensor(prepared.key, (1, T, 1, K), device, fp)
    _require_tensor(prepared.value, (1, T, 1, V), device, fp)
    _require_tensor(prepared.decay, (1, T, 1, K), device, fp)
    fused = prepared.inverse is not None
    _require_tensor(prepared.write, (1, T, 1, V if fused else K), device, fp)
    if fused:
        if prepared.family != "qwen":
            raise ValueError("Fused WY head scan is Qwen-only")
        _require_tensor(prepared.inverse, (1, T, 1, BT), device, fp)
    for name in ("sample_chunk_offsets", "chunk_tok0", "chunk_len", "chunk_block_ids",
                 "chunk_is_block_start", "chunk_commits"):
        _require_tensor(getattr(plan, name),
                        (2,) if name == "sample_chunk_offsets" else (plan.num_chunk,),
                        device, (torch.int32, torch.int64, torch.bool) if name in
                        ("chunk_is_block_start", "chunk_commits") else (torch.int32, torch.int64))
    # Same fixed launch configurations as the existing single-head native
    # slot path. Do not autotune a destination-writing kernel.
    BV = 32
    warps, stages = 2, 2
    if prepared.family == "deepseek":
        BV = 16 if K > 256 and prepared.key.dtype != torch.bfloat16 else 32
        warps = 8 if K > 256 else 4
        stages = 3 if K == 256 and prepared.key.dtype == torch.bfloat16 else 1
    common = dict(
        gk=prepared.decay, snaps=None, h0=source, ht=destination,
        state_slots=None, write_slots=None, SLOT_CAPACITY=0, SPLIT_SLOTS=False,
        sample_chunk_offsets=plan.sample_chunk_offsets, chunk_tok0=plan.chunk_tok0,
        chunk_len=plan.chunk_len, chunk_block_ids=plan.chunk_block_ids,
        chunk_is_block_start=plan.chunk_is_block_start, chunk_commits=plan.chunk_commits,
        H=1, K=K, V=V, BT=BT, BK=max(16, triton.next_power_of_2(K)), BV=BV,
        USE_H0=True, STORE_HT=True, PAGED=False, STORE_SNAPS=False,
        num_warps=warps, num_stages=stages,
    )
    # Import the Triton kernels lazily: state_scan itself requires triton at
    # module level (Linux/CUDA). CPU test patches replace this function, so
    # the import only runs on the real native path.
    from memt_stack.inference.models.common.state_scan import _fwd_h_kernel, _fwd_h_wy_kernel
    grid = (triton.cdiv(V, BV),)
    if fused:
        _fwd_h_wy_kernel[grid](
            key=prepared.key, value=prepared.value, w_gate=prepared.write,
            akk=prepared.inverse, **common,
        )
    else:
        _fwd_h_kernel[grid](
            kg=prepared.key, w_wy=prepared.write, u_wy=prepared.value, **common,
        )
