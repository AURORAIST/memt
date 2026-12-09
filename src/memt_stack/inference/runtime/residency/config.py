"""Explicit Host residency capacity and its supported serving envelope."""


def gpu_slot_capacity(config):
    """Physical GPU slots are authoritative; logical sessions may exceed them."""
    if config.gpu_state_slots is not None:
        return config.gpu_state_slots
    return config.max_sessions_per_rank + config.max_inflight_commits_per_rank


def materialized_state_capacity(config):
    """States that may hold bytes at once; empty sessions wait for first use."""
    slots = config.host_state_capacity or gpu_slot_capacity(config)
    # GPU admission may serialize more configured transactions into fewer
    # physical slots. Keep at least one source and never exceed logical quota.
    return min(
        config.max_sessions_per_rank,
        max(1, slots - config.max_inflight_commits_per_rank),
    )


def validate_residency_config(config):
    for name in (
        "host_state_capacity",
        "host_state_max_bytes",
        "host_state_reserve_bytes",
    ):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"memt_runtime.{name} must be a nonnegative integer")
    backing = config.host_state_backing
    if type(backing) is not str:
        raise ValueError("memt_runtime.host_state_backing must be a path string")
    slots = config.gpu_state_slots
    if slots is not None and (type(slots) is not int or slots < 1):
        raise ValueError("gpu_state_slots must be a positive integer")
    commits = config.max_inflight_commits_per_rank
    if not config.host_state_capacity:
        if config.host_state_max_bytes or backing:
            raise ValueError(
                "Host byte budget and SSD backing require host_state_capacity"
            )
        if slots is not None and slots < 2:
            raise ValueError(
                "gpu_state_slots must be at least two: one source plus one destination"
            )
        return
    if slots is None or not config.host_state_max_bytes:
        raise ValueError(
            "Host residency requires explicit GPU slots and Host byte budget"
        )
    if slots < 2:
        raise ValueError(
            "gpu_state_slots must be at least two: one source plus one destination"
        )
    if config.host_state_capacity < commits + 1:
        raise ValueError(
            "Host capacity must cover all in-flight commits plus one published state"
        )


def max_resident_requests(config):
    """Reserve one extra slot for each possible first commit in a batch."""
    slots = gpu_slot_capacity(config)
    return max(slots // 2, slots - config.max_inflight_commits_per_rank)


def validate_residency_server(args, config):
    from memt_stack.inference.runtime.features import enabled

    if config.coordinated_native:
        if any(getattr(args, name, 1) != 1 for name in (
            "tp_size", "ep_size", "dp_size", "pp_size", "nnodes",
        )):
            raise ValueError("Coordinated native mode requires a single GPU rank")
        if (type(args.max_running_requests) is not int
                or not 1 <= args.max_running_requests <= config.coordinated_max_running_requests):
            raise ValueError("Coordinated native mode requires one running request by default; larger batches require an explicit limit")
        if (not args.disable_overlap_schedule
                or getattr(args, "enable_pdmux", False)
                or not args.disable_radix_cache
                or any(enabled(name) for name in (
                    "MEMORY_DECODE_GRAPH", "NATIVE_RADIX_CACHE", "QUERY_CHUNKS",
                ))):
            raise ValueError("Coordinated native mode requires eager execution and no radix reuse")
        for name in ("prefill", "decode"):
            graph = args.cuda_graph_config
            phase = graph[name] if isinstance(graph, dict) else getattr(graph, name)
            backend = phase["backend"] if isinstance(phase, dict) else phase.backend
            if backend != "disabled":
                raise ValueError("Coordinated native mode disables CUDA graph capture")
    if config.matrix_hbm_bytes:
        if any(getattr(args, name, 1) != 1 for name in ("tp_size", "ep_size", "dp_size", "pp_size", "nnodes")):
            raise ValueError("Page streaming currently requires one GPU rank")
        if not args.disable_overlap_schedule or enabled("MEMORY_DECODE_GRAPH"):
            raise ValueError("Page streaming requires serialized eager Memory execution")
        for name in ("prefill", "decode"):
            graph = args.cuda_graph_config
            phase = graph[name] if isinstance(graph, dict) else getattr(graph, name)
            backend = phase["backend"] if isinstance(phase, dict) else phase.backend
            if backend != "disabled":
                raise ValueError("Page streaming requires prefill and decode graph backends disabled")
    if not config.host_state_capacity:
        return

    if any(
        getattr(args, name, 1) != 1
        for name in ("ep_size", "dp_size", "pp_size", "nnodes")
    ):
        raise ValueError(
            "Host residency supports single-node attention TP with DP/EP/PP size 1"
        )
    if not args.disable_overlap_schedule or getattr(args, "enable_pdmux", False):
        raise ValueError("Host residency requires serialized eager scheduling")
    memory_graph = enabled("MEMORY_DECODE_GRAPH")
    for name in ("prefill", "decode"):
        graph = args.cuda_graph_config
        phase = graph[name] if isinstance(graph, dict) else getattr(graph, name)
        backend = phase["backend"] if isinstance(phase, dict) else phase.backend
        expected = "breakable" if name == "decode" and memory_graph else "disabled"
        if backend != expected:
            raise ValueError(f"Host residency requires {name} backend {expected}")
    running = args.max_running_requests
    if config.gpu_state_slots < 2:
        raise ValueError("Host residency requires at least two GPU slots for a commit")
    if type(running) is not int or not 1 <= running <= max_resident_requests(config):
        raise ValueError(
            "Host residency requires max_running_requests + min(max_running_requests, "
            "max_inflight_commits_per_rank) <= gpu_state_slots"
        )
