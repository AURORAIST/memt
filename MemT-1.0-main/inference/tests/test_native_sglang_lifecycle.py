"""Run the pinned native lifecycle with real pools and synthetic model output."""

import os
from array import array
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from memt_sglang.runtime.control import WorkerControl
from memt_sglang.runtime.executor import MemoryRuntime
from memt_sglang.runtime.state import StatePool

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMT_TEST_NATIVE_SGLANG") != "1",
    reason="requires the patched SGLang serving environment",
)


@pytest.fixture(params=[False, True], ids=["ping-pong", "lazy-ping-pong"])
def native(request):
    from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.chunk_cache import ChunkCache
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from sglang.srt.session.session_controller import SessionController
    from sglang.srt.session.streaming_session import StreamingSession

    device = "cuda" if torch.cuda.is_available() else "cpu"
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=32,
        n_groups=1,
        num_heads=2,
        head_dim=16,
        state_size=4,
        conv_kernel=4,
    )
    pool = HybridReqToTokenPool(
        size=2,
        mamba_size=6,
        mamba_spec_state_size=0,
        max_context_len=16,
        device=device,
        enable_memory_saver=False,
        cache_params=Mamba2CacheParams(shape=shape, layers=[0]),
        mamba_layer_ids=[0],
        enable_mamba_extra_buffer=True,
        enable_mamba_extra_buffer_lazy=request.param,
    )
    kv = TokenToKVPoolAllocator(16, torch.bfloat16, device, None, False)
    cache = StreamingSession(
        ChunkCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=kv,
                page_size=1,
            )
        )
    )
    controller = SessionController(cache)
    runtime = MemoryRuntime(
        StatePool(
            {0: (1, 2)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device=device,
        )
    )
    scheduler = SimpleNamespace(
        tree_cache=cache,
        session_controller=controller,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        chunked_req=None,
        waiting_queue=[],
        enable_hicache_storage=False,
        ipc_channels=SimpleNamespace(send_to_tokenizer=Mock()),
        disaggregation_mode=DisaggregationMode.NULL,
        dllm_config=None,
        grammar_manager=Mock(),
        ps=SimpleNamespace(pp_size=1),
        running_batch=None,
        last_batch=None,
    )
    worker = WorkerControl(scheduler)
    worker.dispatch({"action": "create", "session": "s", "retain_kv": True})
    return scheduler, worker, pool, kv


def _request(scheduler, rid):
    from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    request = TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=array("q", [1, 2]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=SessionParams(id="s"),
    )
    return scheduler.session_controller.get("s").create_req(request, None, 128)


def _finish(scheduler, pool, kv, req):
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH, ReqKvInfo

    assert pool.alloc([req]) is not None
    token_count = len(req.origin_input_ids)
    token_slots = kv.alloc(token_count)
    assert token_slots is not None
    pool.req_to_token[req.req_pool_idx, :token_count] = token_slots
    req.kv = ReqKvInfo(kv_allocated_len=token_count, swa_evicted_seqlen=0)
    req.kv_committed_len = token_count
    track = req.mamba_ping_pong_track_buffer
    mamba_state_slots = torch.cat((req.mamba_pool_idx.reshape(1), track[track >= 0]))
    state = pool.mamba_pool.mamba_cache
    for tensor in [*state.conv, state.temporal]:
        tensor[:, mamba_state_slots] = 1
    req.finished_reason = FINISH_LENGTH(length=0)
    req._refresh_fill_ids()
    assert scheduler.tree_cache.try_cache_finished_req(req)
    assert not scheduler.session_controller.get("s")._inflight
    assert "s" in scheduler.tree_cache.slots


def _assert_pools_released(pool, kv):
    assert sorted(pool.free_slots) == [1, 2]
    assert sorted(pool.mamba_allocator.free_slots.tolist()) == list(range(1, 7))
    assert kv.available_size() == 16
    assert sorted(kv.free_pages.tolist()) == list(range(1, 17))


def test_native_queue_abort_and_deferred_close(native):
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler

    scheduler, worker, pool, kv = native
    session = scheduler.session_controller.get("s")
    req = _request(scheduler, "queued")
    assert session._inflight
    scheduler.waiting_queue.append(req)
    Scheduler.abort_request(scheduler, AbortReq(rid=req.rid))
    assert not scheduler.waiting_queue
    assert not session._inflight
    _assert_pools_released(pool, kv)

    req = _request(scheduler, "finish-before-close")
    assert worker.dispatch({"action": "close", "session": "s"}) == {"status": "closing"}
    assert session.close_on_finish
    _finish(scheduler, pool, kv, req)
    scheduler.session_controller.maybe_reap(monotonic(), interval=0)
    assert req.session is None
    assert "s" not in scheduler.session_controller
    assert "s" not in scheduler.tree_cache.slots
    assert worker.dispatch({"action": "close", "session": "s"}) == {"status": "closed"}
    assert worker.dispatch({"action": "close", "session": "s"}) == {"status": "closed"}
    _assert_pools_released(pool, kv)


def test_publish_releases_native_state_and_reopens_empty_session(native):
    scheduler, worker, pool, kv = native
    old_native = scheduler.session_controller.get("s")
    _finish(scheduler, pool, kv, _request(scheduler, "before-publish"))
    assert worker.dispatch({"action": "status", "session": "s"})["kv"]["resident"]
    worker.dispatch({"action": "begin", "session": "s", "transaction": "txn"})
    candidate = worker.sessions.transactions["s"].slot
    memory_pool = worker.runtime.pool
    memory_pool.storage[0][candidate].fill_(7)
    worker.dispatch({"action": "publish", "session": "s", "transaction": "txn"})

    _assert_pools_released(pool, kv)
    assert scheduler.session_controller.get("s") is not old_native
    assert "s" not in scheduler.tree_cache.slots
    assert memory_pool.sessions["s"] == candidate
    assert torch.equal(
        memory_pool.storage[0][candidate],
        torch.full_like(memory_pool.storage[0][candidate], 7),
    )

    # A new request allocates fresh state through the native request pool.
    req = _request(scheduler, "after-publish")
    _finish(scheduler, pool, kv, req)
    assert req.mamba_needs_clear
    worker.dispatch({"action": "close", "session": "s"})
    _assert_pools_released(pool, kv)
