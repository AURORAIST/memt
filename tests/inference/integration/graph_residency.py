"""Replay captured checkpoint readers as three Host-backed sessions share one GPU slot."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from checkpoint_fixture import load_memory_blocks

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.execution.memory_graph import MemoryDecodeGraph
from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.paged import PagedStatePool


def validate(checkpoint):
    config, blocks = load_memory_blocks(checkpoint)
    shapes = {layer: config.state_shapes[layer] for layer in blocks}
    pool = PagedStatePool(
        shapes,
        max_sessions_per_rank=3,
        max_inflight_commits_per_rank=1,
        device="cuda",
        gpu_slots=1,
    )
    host = HostStatePool(
        shapes, config=HostPoolConfig(4, 4 * state_bytes_per_session(shapes))
    )
    runtime = MemoryRuntime(pool, host_pool=host)
    sessions = runtime.worker_sessions
    manager = MemoryDecodeGraph(
        SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
    )
    manager.allocate(2, "cuda")
    hidden = torch.ones(2, config.hidden_size, dtype=torch.bfloat16, device="cuda")
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        for layer, block in blocks.items():
            manager.read(layer, hidden, block)
    torch.cuda.current_stream().wait_stream(capture)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture):
        for layer, block in blocks.items():
            manager.read(layer, hidden, block)

    for index, session in enumerate(("a", "b", "c"), 1):
        sessions.create(session)
        handle = sessions.sessions[session]
        sessions.states.materialize(handle)
        record = sessions.states.resolve(handle)
        op = sessions.states.begin_import(handle)
        for storage in host.storage.values():
            storage[record.host_slot.slot_id].fill_(index * 0.125)
        sessions.states.mark_imported(handle, has_memory=True, operation=op)

    mode = SimpleNamespace(is_decode=lambda: True, is_idle=lambda: False)
    generations = []
    for session in ("a", "c", "b", "a"):
        rid = f"memt|{session}|query|g"
        sessions.prepare(rid)
        runtime.begin(SimpleNamespace(rids=[rid], forward_mode=mode), graph=True)
        record = sessions.states.resolve(sessions.sessions[session])
        generations.append(record.physical.generation)
        manager.upload(runtime)
        graph.replay()
        for layer, block in blocks.items():
            states = host.storage[layer][record.host_slot.slot_id].to("cuda")
            # Match captured projection batch size including the masked row.
            states = states.expand(2, -1, -1, -1).contiguous()
            expected, _ = block.packed(
                hidden, states, lengths=(1, 1), commit=False, write_states=states
            )
            expected[1].zero_()
            torch.testing.assert_close(
                manager.residuals[layer, 2], expected, atol=0, rtol=0
            )
        runtime._layers.update(blocks)
        runtime.finish(True)
        sessions.fence(session)
    assert len(set(generations)) == 4 and manager.uploads >= 1
    runtime.close()
    print(
        f"Passed {manager.replays} CUDA graph replays across slot generations {generations}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    with torch.inference_mode():
        validate(parser.parse_args().checkpoint)
