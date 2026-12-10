# 安装入口：组合捕获、元数据、回放共识与执行证据钩子。

"""Installer composition for Flash prefill worker hooks."""

from memt_stack.inference.runtime.execution.flash_prefill.capture_hooks import (
    install_capture_hook,
    install_metadata_hook,
)
from memt_stack.inference.runtime.execution.flash_prefill.intent import (
    explicit_capture_config,
)
from memt_stack.inference.runtime.execution.flash_prefill.replay_hooks import (
    install_execute_evidence,
    install_replay_consensus,
)


def install_worker_hooks(
    intent,
    runner_cls,
    attention_cls,
    model_runner_cls,
    *,
    gather,
    rank,
    emit,
    synchronize,
    memory,
    replay_observer=None,
):
    """Install before constructing any Flash PrefillCudaGraphRunner.

    gather must all-gather Python objects on the full TP=DP4 CPU group in rank
    order. emit persists per-rank evidence; it must not swallow failures.
    No worker creation, CUDA allocation or capture happens during installation.
    Capture errors abort construction; the service must not publish readiness.
    synchronize is used for capture only. Optional replay_observer receives host
    events and owns any diagnostic synchronization; exceptions propagate.
    """
    explicit_capture_config(intent)
    if replay_observer is not None and not callable(replay_observer):
        raise TypeError("replay_observer must be callable or None")
    if getattr(runner_cls, "_memt_flash_capture_gate", False):
        raise RuntimeError("Flash capture gate already installed")
    install_metadata_hook(attention_cls)
    install_capture_hook(
        intent, runner_cls, gather, emit, synchronize, memory, replay_observer
    )
    install_replay_consensus(
        intent, runner_cls, model_runner_cls, gather, rank, emit, replay_observer
    )
    install_execute_evidence(runner_cls, emit, replay_observer)
    runner_cls._memt_flash_capture_gate = True


def install_native_worker(intent, *, emit, replay_observer=None):
    """Production worker wiring; call on all four workers before model loading.

    Parent passes explicit_capture_config() in prefill JSON and calls
    validate_capture_request() after ServerArgs resolution. This function is
    intentionally not auto-enabled by importing the module.
    """
    if replay_observer is not None and not callable(replay_observer):
        raise TypeError("replay_observer must be callable or None")
    import torch
    from sglang.srt.distributed.parallel_state import get_world_group
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )
    from sglang.srt.runtime_context import get_parallel

    def gather(value):
        output = [None] * intent.dp_size
        torch.distributed.all_gather_object(
            output, value, group=get_world_group().cpu_group
        )
        return output

    def memory():
        free, total = torch.cuda.mem_get_info()
        return {
            "free_bytes": free,
            "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    def ranked_emit(event):
        emit({**event, "dp_rank": get_parallel().attn_dp_rank})

    def ranked_observer(event):
        replay_observer({**event, "dp_rank": get_parallel().attn_dp_rank})

    install_worker_hooks(
        intent,
        PrefillCudaGraphRunner,
        DeepseekV4AttnBackend,
        ModelRunner,
        gather=gather,
        rank=lambda: get_parallel().attn_dp_rank,
        emit=ranked_emit,
        synchronize=torch.cuda.synchronize,
        memory=memory,
        replay_observer=ranked_observer if replay_observer is not None else None,
    )
