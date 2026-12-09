"""Checkpoint-backed CUDA state and the serving control dispatcher for two ranks."""

import hashlib
import json
import os
from types import SimpleNamespace

import torch
from checkpoint_fixture import load_memory_blocks
from state_batch_regression import Mode

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.rank.agreement import RankAgreement
from memt_stack.inference.runtime.rank.control import dispatch_rank_control
from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.paged import PagedStatePool


def tensor_hash(tensor):
    host = tensor.detach().cpu().contiguous()
    return hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest()


class RankCudaFixture:
    def __init__(self, checkpoint, directory, rank, group, state_layout="contiguous"):
        self.config, self.blocks = load_memory_blocks(checkpoint)
        shapes = {layer: self.config.state_shapes[layer] for layer in self.blocks}
        gpu = PagedStatePool(
            shapes,
            max_sessions_per_rank=3,
            max_inflight_commits_per_rank=1,
            gpu_slots=3,
            device="cuda", backend_layout=state_layout,
        )
        host = HostStatePool(
            shapes, config=HostPoolConfig(4, 4 * state_bytes_per_session(shapes))
        )
        self.runtime = MemoryRuntime(gpu, host_pool=host, ranks=RankAgreement(group))
        self.sessions = self.runtime.worker_sessions
        self.spare = gpu.take_slot() if rank else None
        self.scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model=SimpleNamespace(memt_runtime=self.runtime)
                )
            ),
            ps=SimpleNamespace(attn_tp_rank=rank),
            forward_stream=torch.cuda.current_stream(),
            abort_request=lambda request: None,
        )
        os.environ.update(
            MEMT_MEMORY_ENCODING="test",
            MEMT_STATE_DIRECTORY=str(directory),
            MEMT_HF_SNAPSHOT_IDENTITY="rank-cuda-checkpoint",
        )
        self.observations = {}
        self.rank = rank

    def command(self, action, session="a", **values):
        envelope = dict(action=action, session=session, **values)
        return dispatch_rank_control(
            self.scheduler, envelope, json.dumps(envelope, sort_keys=True)
        )

    def forward(self, label, *, fail=False, query=False):
        length = 1 if query else 65
        rid = f"memt|a|{'query' if query else 'commit:65'}|{label}"
        self.command(
            "prepare", request_id=rid, **({} if query else {"transaction": "t"})
        )
        batch = SimpleNamespace(
            rids=[rid],
            forward_mode=Mode(query),
            extend_seq_lens_cpu=[length],
            extend_prefix_lens_cpu=[0],
        )
        self.runtime.begin(batch)
        binding = self.runtime._resolved_states[rid]
        hidden = torch.randn(
            length, self.config.hidden_size, generator=torch.Generator().manual_seed(71)
        ).to("cuda", torch.bfloat16)
        hashes = {}
        for index, (layer, block) in enumerate(self.blocks.items()):
            if fail and self.rank and index == 1:
                break
            state = self.runtime.pool.read_layer(binding.slot_id, layer).clone()
            expected, final = block.packed(
                hidden, state, lengths=(length,), commit=not query, write_states=state
            )
            output = hidden.new_empty((length, block.value_dim))
            self.runtime.run_layer(layer, hidden, output, block)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            if final is not None:
                torch.testing.assert_close(
                    self.runtime.pool.read_layer(binding.write_slot_id, layer),
                    final,
                    rtol=0,
                    atol=0,
                )
            hashes[str(layer)] = tensor_hash(output)
        self.runtime.finish(True)
        self.command("fence")
        self.observations[label] = dict(
            hashes=hashes, slot=binding.slot_id, generation=binding.slot_generation
        )

    def close(self):
        self.observations["resources"] = dict(
            pool_bytes=self.runtime.pool.nbytes,
            host_bytes=self.runtime.host_pool.nbytes,
            pinned_staging_bytes=self.runtime.host_pool.staging_nbytes,
            counters=self.runtime.metrics_snapshot()["counters"],
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        self.runtime.close()
        if self.spare is not None:
            self.runtime.pool.return_slot(self.spare)
