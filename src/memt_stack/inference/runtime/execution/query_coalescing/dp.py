# DP 注意力下的合并：广播/交换观测并决定所有 rank 是否一起放行。

"""DP query coalescing decision exchange."""

import logging
import time

from memt_stack.inference.runtime.execution.query_coalescing.local import QueryCoalescer

logger = logging.getLogger(__name__)


def _broadcast_decision(scheduler, decision):
    import torch

    values = [decision]
    # Without DP attention every rank runs the same batch; rank 0 of the
    # attention-TP group owns the wall clock so rank clocks cannot diverge
    # before model collectives. A single-rank group needs no broadcast.
    if scheduler.ps.attn_tp_size == 1:
        return decision
    torch.distributed.broadcast_object_list(
        values, src=0, group=scheduler.attn_tp_cpu_group
    )
    return values[0]


def _wait_for_input(scheduler, timeout_ms):
    import zmq

    # Watch both native ingress sockets, including abort and control RPCs.
    # Poll only reports readiness; the native receiver still owns all reads.
    poller = zmq.Poller()
    receiver = scheduler.request_receiver
    for sock in (receiver.recv_from_tokenizer, receiver.recv_from_rpc):
        if sock is not None:
            poller.register(sock, zmq.POLLIN)
    poller.poll(timeout_ms)


def dp_decision(observations, config):
    """One decision from [busy, query count, input tokens, remaining ms] per rank."""
    count = sum(row[1] for row in observations)
    tokens = sum(row[2] for row in observations)
    remaining = min((row[3] for row in observations if row[1]), default=0)
    if any(row[0] for row in observations) or not count:
        reason = "bypass"
    elif count >= config.target_requests:
        reason = "request_target"
    elif tokens >= config.target_tokens:
        reason = "token_target"
    elif remaining <= 0:
        reason = "deadline"
    else:
        reason = "wait"
    return dict(
        wait=reason == "wait",
        reason=reason,
        requests=int(count),
        tokens=int(tokens),
        remaining_ms=max(0, remaining),
    )


def _exchange_dp_observation(scheduler, observation):
    import torch
    from sglang.srt.distributed.parallel_state import get_world_group

    group = get_world_group()
    # Every DP rank enters once per scheduling iteration, including empty ranks.
    # This is CPU scheduling metadata, independent of TP1 memory computation.
    world = scheduler.server_args.dp_size
    if group.world_size != world:
        raise RuntimeError(
            "Flash coalescing requires one attention-DP rank per world rank"
        )
    values = torch.zeros((world, 4), dtype=torch.float64)
    values[group.rank_in_group] = torch.tensor(observation, dtype=torch.float64)
    torch.distributed.all_reduce(values, group=group.cpu_group)
    return values.tolist()


def _dp_prefill(scheduler, native, config, prefill_delayer_single_pass, running_batch):
    if scheduler.ps.attn_tp_size != 1:
        raise RuntimeError("DP query coalescing requires attention TP1 (tp == dp)")
    policy = getattr(scheduler, "_memt_query_coalescer", None)
    if policy is None:
        policy = scheduler._memt_query_coalescer = QueryCoalescer(config)
    # Native DP attention gives every rank an idle placeholder when any rank
    # executes a forward. Therefore last_batch is None on all ranks together.
    # Reuse that global fact while busy instead of adding a CPU collective to
    # every decode token; coalescing only starts after a globally idle iteration.
    if scheduler.last_batch is not None:
        policy.clear()
        return native(scheduler, prefill_delayer_single_pass, running_batch)
    busy = (
        not running_batch.is_empty()
        or running_batch.batch_is_full
        or scheduler.chunked_req is not None
        or bool(getattr(scheduler, "result_queue", ()))
    )
    requests = []
    records = (
        scheduler.tp_worker.model_runner.model.memt_runtime.worker_sessions.requests
    )
    for req in scheduler.waiting_queue:
        record = records.get(req.rid)
        if record is None or record.complete or record.request.operation != "query":
            busy = True
            break
        requests.append((req.rid, len(req.origin_input_ids)))
    now = time.monotonic()
    if busy or not requests:
        policy.clear()
        observation = [int(busy), 0, 0, 0]
    else:
        local = policy.decide(requests, now)
        observation = [
            0,
            len(requests),
            local["tokens"],
            (local["deadline"] - now) * 1000,
        ]
    decision = dp_decision(_exchange_dp_observation(scheduler, observation), config)
    if decision["wait"]:
        # Count collective time against the budget. Each rank polls its own
        # ingress; the next metadata exchange reunites ranks before admission.
        scheduler._memt_query_wait_deadline = now + decision["remaining_ms"] / 1000
        return None, running_batch
    if decision["reason"] == "bypass":
        policy.clear()
    elif scheduler.ps.dp_rank == 0:
        logger.info(
            "MemT DP query coalescing: reason=%s requests=%d tokens=%d max_wait_ms=%.3f",
            decision["reason"],
            decision["requests"],
            decision["tokens"],
            config.wait_ms,
        )
    return native(scheduler, prefill_delayer_single_pass, running_batch)
