"""Test-only annotations and allocation evidence; normal serving is unchanged."""

import functools
import os
import time


def install():
    import torch
    from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
        BreakableCudaGraphBackend,
    )

    from memt_stack.inference.models.common.matrix_adapter import MemTMatrixAdapter
    from memt_stack.inference.models.qwen import layer
    from memt_stack.inference.models.qwen.integration import QwenMemoryHooks
    from memt_stack.inference.runtime.execution.executor import MemoryRuntime
    from memt_stack.inference.runtime.execution.graph_ownership import GraphPoolOwners
    from memt_stack.inference.runtime.execution.memory_graph import MemoryDecodeGraph
    from memt_stack.inference.runtime.server import http
    from memt_stack.inference.runtime.server.control import WorkerControl

    replays = {"prefill": 0, "decode": 0}
    memory_replays = 0
    host_calls = {}

    def profiled_call(scope, function, *args, **kwargs):
        # Ordinary timing must not pay record_function cost at every eager
        # layer while the captured candidate bypasses those Python wrappers.
        if torch.autograd._profiler_enabled():
            with torch.profiler.record_function("memt.profile." + scope):
                return function(*args, **kwargs)
        return function(*args, **kwargs)

    def measured_call(scope, function, *args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return profiled_call(scope, function, *args, **kwargs)
        finally:
            elapsed = (time.perf_counter_ns() - started) / 1000
            row = host_calls.setdefault(scope, dict(calls=0, wall_us=0.0))
            row["calls"] += 1
            row["wall_us"] += elapsed

    backend_init, backend_replay = (
        BreakableCudaGraphBackend.__init__,
        BreakableCudaGraphBackend.replay,
    )

    def observed_init(self, runner, *args, **kwargs):
        backend_init(self, runner, *args, **kwargs)
        self._resident_profile_phase = (
            "prefill" if "Prefill" in type(runner).__name__ else "decode"
        )

    def observed_replay(self, *args, **kwargs):
        nonlocal memory_replays
        runtime = getattr(self._model_runner.model, "memt_runtime", None)
        if (
            runtime is not None
            and runtime.plan is not None
            and any(
                sample.request.operation == "commit" for sample in runtime.plan.samples
            )
        ):
            raise RuntimeError("A write reached native Graph replay")
        result = measured_call(
            "native." + self._resident_profile_phase + "_replay",
            backend_replay,
            self,
            *args,
            **kwargs,
        )
        if not self._debug_eager:
            replays[self._resident_profile_phase] += 1
            hooks = getattr(self._model_runner.model, "_memory_hooks", None)
            if (
                self._resident_profile_phase == "decode"
                and getattr(hooks, "memory_decode_graph", None) is not None
            ):
                memory_replays += 1
        return result

    BreakableCudaGraphBackend.__init__ = observed_init
    BreakableCudaGraphBackend.replay = observed_replay

    def annotate(owner, name, scope):
        original = getattr(owner, name)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            call = (
                measured_call
                if scope
                in {
                    "management.begin",
                    "management.finish",
                    "management.graph_metadata",
                }
                else profiled_call
            )
            result = call(scope, original, *args, **kwargs)
            if owner is MemoryRuntime and name == "begin" and result.samples:
                histogram = getattr(args[0], "_resident_batch_steps", {})
                size = str(len(result.samples))
                histogram[size] = histogram.get(size, 0) + 1
                args[0]._resident_batch_steps = histogram
            if (
                owner is MemoryRuntime
                and name == "run_layer"
                and any(sample.decode for sample in args[0].plan.samples)
            ):
                args[0]._resident_eager_decode_layers = (
                    getattr(args[0], "_resident_eager_decode_layers", 0) + 1
                )
            return result

        setattr(owner, name, wrapped)

    for name, scope in [
        ("begin", "management.begin"),
        ("finish", "management.finish"),
        ("run_layer", "layer"),
        ("_execute_matrix", "execute"),
    ]:
        annotate(MemoryRuntime, name, scope)
    for name in ("plan", "_verify_parameters"):
        annotate(MemTMatrixAdapter, name, "management." + name)
    for name, scope in [
        ("upload", "management.graph_metadata"),
        ("_upload_metadata", "management.graph_metadata_copy"),
        ("_metadata_buffer", "management.graph_metadata_buffer"),
    ]:
        annotate(MemoryDecodeGraph, name, scope)
    annotate(GraphPoolOwners, "validate", "management.graph_ownership")
    for name, scope in [
        ("packed_query_pages", "compute.query"),
        ("packed_commit_pages", "compute.commit"),
        ("_write_gates", "compute.gates"),
    ]:
        annotate(layer.QwenMemoryBlock, name, scope)
    for name, scope in [
        ("slot_snapshot_read", "compute.state_read"),
        ("memt_gdn2_read_fwd", "compute.state_read"),
        ("token_memory_packed", "compute.state_update"),
        ("l2norm", "compute.normalization"),
    ]:
        annotate(layer, name, scope)
    annotate(layer.MemTRMSNormGated, "forward", "compute.output_norm_gate")
    inject = QwenMemoryHooks._inject

    def annotated_inject(self, index):
        original = inject(self, index)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            return profiled_call("compute.inject", original, *args, **kwargs)

        return wrapped

    QwenMemoryHooks._inject = annotated_inject
    metrics, install_http = WorkerControl._metrics, http.install_http

    def observed_metrics(self, envelope):
        result = metrics(self, envelope)
        pool = self.runtime.pool
        hooks = self.scheduler.tp_worker.model_runner.model._memory_hooks
        memory = getattr(hooks, "memory_decode_graph", None)
        resolutions = getattr(
            self.runtime._matrix_bridge.segments, "page_resolutions", None
        )
        result["resident_profile"] = dict(
            host_backed=pool.host_backed,
            external_storage=self.runtime.external_storage,
            state_pool_bytes=pool.nbytes,
            torch_allocated_bytes=torch.cuda.memory_allocated(),
            torch_reserved_bytes=torch.cuda.memory_reserved(),
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            actual_graph_replays=dict(replays),
            native_batch_steps=dict(getattr(self.runtime, "_resident_batch_steps", {})),
            eager_memory_decode_layer_calls=getattr(
                self.runtime, "_resident_eager_decode_layers", 0
            ),
            host_call_wall_us={key: dict(value) for key, value in host_calls.items()},
            page_resolution_cache=resolutions.metrics()
            if resolutions is not None
            else None,
            native_prefix_cache=result.get("native_prefix_cache"),
            memory_graph=dict(
                enabled=memory is not None,
                actual_replays=memory_replays,
                prepared_layers=sorted({layer for layer, _ in memory.prepared})
                if memory
                else [],
                capture_buckets=sorted(memory.capture_buckets) if memory else [],
                replay_preparations=memory.replays if memory else 0,
                metadata_uploads=memory.uploads if memory else 0,
                host_metadata_buffers=len(memory._host_buffers) if memory else 0,
                host_metadata_bytes=sum(
                    item[0].numel() * item[0].element_size()
                    for item in memory._host_buffers
                )
                if memory
                else 0,
                host_metadata_buffer_limit=memory.METADATA_BUFFER_LIMIT
                if memory
                else 0,
                metadata_backpressure=memory.metadata_backpressure if memory else 0,
            ),
        )
        return result

    def isolated_http(server, identity, **kwargs):
        service = install_http(server, identity, **kwargs)

        async def audit():
            return (await service.channel().call(0, "metrics"))["resident_profile"]

        server.app.add_api_route("/memt/resident_profile", audit, methods=["GET"])
        return service

    WorkerControl._metrics = observed_metrics
    http.install_http = isolated_http


if os.environ.get("MEMT_RESIDENT_PROFILE") == "1":
    install()

if __name__ == "__main__":
    from memt_stack.inference.launch import main

    main()
