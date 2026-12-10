# 捕获执行：验证 Flash 模型身份并运行真实原生捕获，失败即中止。

"""Flash capture attempt execution."""


def _is_flash(model_runner):
    config = getattr(getattr(model_runner, "model_config", None), "hf_config", None)
    return getattr(config, "model_type", None) == "memt_deepseek_v4"


def capture_attempt(runner, intent, native_capture, *, emit, synchronize, memory):
    """Run real native capture; errors propagate and partial graphs never pass."""
    before = memory()
    emit({"event": "capture_enter", "tokens": list(intent.capture_tokens), **before})
    try:
        result = native_capture()
        synchronize()
        graphs = runner.backend._graphs
        segments = {key.size: len(graph._segments) for key, graph in graphs.items()}
        if (
            set(segments) != set(intent.capture_tokens)
            or not all(segments.values())
            or set(runner.attn_metadata_buffers or {}) != set(intent.capture_tokens)
        ):
            raise RuntimeError("Incomplete Flash capture registry or metadata")
        after = memory()
        free_before, free_after = before.get("free_bytes"), after.get("free_bytes")
        sampled = (
            (free_before, free_after)
            if all(type(n) is int for n in (free_before, free_after))
            else ()
        )
        emit(
            {
                "event": "capture_return",
                "segments": segments,
                "actual": {"backend": "breakable", "status": "captured"},
                "sampled_min_free_bytes": min(sampled) if sampled else None,
                "free_delta_bytes": free_before - free_after if sampled else None,
                "peak_scope": "process_lifetime",
                **after,
            }
        )
        return result
    except Exception as error:
        emit({"event": "capture_error", "error_type": type(error).__name__})
        raise
