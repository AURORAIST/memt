"""Deterministic scripted mixes and strict cross-mode evidence checks."""

MIXES = {"read_mostly": (1, 9), "balanced": (1, 1), "write_mostly": (3, 1)}


def schedule(name, *, events=20, sessions=4):
    writes, reads = MIXES[name]
    block = writes + reads
    if events < 1 or sessions < 1 or events % block:
        raise ValueError("The trace must contain complete positive blocks")
    return [
        dict(
            sequence=i,
            session=(i // block + i % block) % sessions,
            operation="commit" if i % block < writes else "query",
        )
        for i in range(events)
    ]


def replay_delta(before, after):
    result = {phase: after[phase] - before[phase] for phase in ("prefill", "decode")}
    if any(value < 0 for value in result.values()):
        raise ValueError("Replay counters went backwards")
    return result


def waves(events, concurrency):
    """Preserve per-session order and the server's two-commit admission limit."""
    if concurrency not in (1, 4):
        raise ValueError("Use the preregistered concurrency of one or four")
    current, sessions, writers = [], set(), 0
    for event in events:
        write = event["operation"] == "commit"
        if current and (
            len(current) == concurrency
            or event["session"] in sessions
            or writers + write > 2
        ):
            yield current
            current, sessions, writers = [], set(), 0
        current.append(event)
        sessions.add(event["session"])
        writers += write
    if current:
        yield current


def user_streams(events):
    """Independent users retain their own dependency order, without global barriers."""
    grouped = {}
    for event in events:
        grouped.setdefault(event["session"], []).append(event)
    return list(grouped.values())


def memory_delta(before, after):
    return dict(
        actual_replays=after["memory_graph"]["actual_replays"]
        - before["memory_graph"]["actual_replays"],
        preparations=after["memory_graph"]["replay_preparations"]
        - before["memory_graph"]["replay_preparations"],
        eager_decode_layers=after["eager_memory_decode_layer_calls"]
        - before["eager_memory_decode_layer_calls"],
    )


def host_call_delta(before, after):
    result = {}
    previous = before["host_call_wall_us"]
    for scope, row in after["host_call_wall_us"].items():
        old = previous.get(scope, dict(calls=0, wall_us=0.0))
        result[scope] = {key: row[key] - old[key] for key in ("calls", "wall_us")}
        if any(value < 0 for value in result[scope].values()):
            raise ValueError("Host call counters went backwards")
    return result


def compare(eager, graph, *, reference_has_graph=False, workloads=None):
    workloads = list(MIXES) if workloads is None else list(workloads)
    if (
        not workloads
        or len(set(workloads)) != len(workloads)
        or any(name not in MIXES for name in workloads)
    ):
        raise ValueError("Invalid declared workloads")
    if eager.get("execution_strategy", "waves") != graph.get(
        "execution_strategy", "waves"
    ):
        raise ValueError("Different client execution strategies")
    if eager.get("concurrency", 1) != graph.get("concurrency", 1):
        raise ValueError("Different client concurrency")
    if not all(
        r.get("completed") and r.get("source_unchanged") for r in (eager, graph)
    ):
        raise ValueError("Incomplete or source-mutated run")
    if [c["label"] for c in eager["cells"]] != workloads or [
        c["label"] for c in graph["cells"]
    ] != workloads:
        raise ValueError("Missing or duplicate workload cell")
    for left, right in zip(eager["cells"], graph["cells"], strict=True):
        expected = schedule(left["label"])
        for cell in (left, right):
            rows = cell["correctness"]
            if len(rows) != len(expected):
                raise ValueError("Incomplete correctness trace")
            for request, row in zip(expected, rows, strict=True):
                if any(row[key] != value for key, value in request.items()):
                    raise ValueError("Request trace changed")
                if len(row["published_after"]) != 6:
                    raise ValueError("Incomplete published state")
                if (
                    row["operation"] == "query"
                    and row["published_before"] != row["published_after"]
                ):
                    raise ValueError("Query mutated memory")
                if row["operation"] == "commit" and any(row["graph_delta"].values()):
                    raise ValueError("A write replayed a query graph")
        keys = ("output_ids", "published_before", "published_after")
        if any(
            any(a[key] != b[key] for key in keys)
            for a, b in zip(left["correctness"], right["correctness"], strict=True)
        ):
            raise ValueError("Eager/Graph correctness differs")
        if len(left["timing"]) != len(right["timing"]) or not left["timing"]:
            raise ValueError("Incomplete timing repetitions")
        for a, b in zip(left["timing"], right["timing"], strict=True):
            if len(a["rows"]) != len(expected) or len(b["rows"]) != len(expected):
                raise ValueError("Incomplete timing trace")
            if [r["output_ids"] for r in a["rows"]] != [
                r["output_ids"] for r in b["rows"]
            ]:
                raise ValueError("Timed output tokens differ")
            if a["published_after"] != b["published_after"]:
                raise ValueError("Timed final states differ")
            for states in (a["published_after"], b["published_after"]):
                if len(states) != 4 or any(
                    len(value) != 6 for value in states.values()
                ):
                    raise ValueError("Timed final states are incomplete")
        if not reference_has_graph and (
            any(left["profile"]["graph_delta"].values())
            or left["profile"]["cuda_graph_launches"]
        ):
            raise ValueError("Eager arm unexpectedly replayed a graph")
        if reference_has_graph and (
            left["profile"]["cuda_graph_launches"] < 1
            or not all(
                any(row["graph_delta"][phase] > 0 for row in left["correctness"])
                for phase in ("prefill", "decode")
            )
        ):
            raise ValueError("Reference backbone Graph did not replay")
        if not all(
            any(row["graph_delta"][phase] > 0 for row in right["correctness"])
            for phase in ("prefill", "decode")
        ):
            raise ValueError("Graph mode did not actually replay both phases")
        if right["profile"]["cuda_graph_launches"] < 1:
            raise ValueError("No native CUDA Graph launch observed")
        if left["profile"]["output_ids"] != right["profile"]["output_ids"]:
            raise ValueError("Profiled output tokens differ")
        if len(right["profile"]["output_ids"]) != sum(MIXES[right["label"]]):
            raise ValueError("Profiled request block is incomplete")
    return dict(
        query_tokens_exact=True,
        published_states_exact=True,
        write_graph_veto=True,
        actual_prefill_and_decode_replays=True,
        timing_acceptance=False,
    )


def compare_memory_graph(reference, candidate, *, workloads=None):
    result = compare(
        reference, candidate, reference_has_graph=True, workloads=workloads
    )
    for left, right in zip(reference["cells"], candidate["cells"], strict=True):
        profile = right["profile"]
        graph = profile["allocation"]["memory_graph"]
        if not graph["enabled"] or graph["prepared_layers"] != [3, 7, 11, 15, 19, 23]:
            raise ValueError("All six memory layers must be captured")
        delta = profile["memory_progress"]
        if not (
            delta["actual_replays"]
            == delta["preparations"]
            == profile["graph_delta"]["decode"]
            > 0
        ):
            raise ValueError(
                "Memory preparation and successful decode replays disagree"
            )
        if delta["eager_decode_layers"]:
            raise ValueError("Memory decode still executed eager layers")
        if left["profile"]["allocation"]["memory_graph"]["enabled"]:
            raise ValueError("Reference already enabled memory capture")
        if (
            graph["host_metadata_buffer_limit"] != 2
            or not 0 < graph["host_metadata_buffers"] <= 2
            or graph["host_metadata_bytes"] > 3136
        ):
            raise ValueError("Pinned metadata exceeds its fixed bound")
        for row in right["correctness"]:
            if (
                row["operation"] == "commit"
                and row["memory_progress"]["actual_replays"]
            ):
                raise ValueError("A write reached memory replay")
    return dict(
        result,
        memory_capture_all_layers=True,
        decode_memory_eager_layers_zero=True,
        pinned_metadata_bounded=True,
    )
