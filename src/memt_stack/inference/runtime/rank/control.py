"""Serialize a scheduler control command and agree on its logical result."""

import torch
import torch.distributed as dist

from memt_stack.inference.runtime.server.control import WorkerControl


def dispatch_rank_control(scheduler, envelope, request_id):
    runtime = scheduler.tp_worker.model_runner.model.memt_runtime
    ranks = runtime.ranks
    session = envelope.get("session")
    ranks.ensure_ready(envelope["action"])

    def prepare():
        scheduler.forward_stream.synchronize()
        return WorkerControl(scheduler)

    with torch.cuda.stream(scheduler.forward_stream):
        controller = ranks.run(
            "control admission",
            prepare,
            signature=lambda _: (request_id, session in runtime.kv_sessions),
        )

        sessions = runtime.worker_sessions
        existed = session in sessions.sessions
        previous_txn = sessions.transactions.get(session)
        previous_latest = sessions.latest.get(session)
        records = set(sessions.states.records)

        def rollback():
            with sessions._state_lock:
                if (
                    envelope["action"] == "create"
                    and not existed
                    and session in sessions.sessions
                ):
                    controller._close(envelope)
                elif (
                    envelope["action"] == "begin"
                    and previous_txn is None
                    and session in sessions.transactions
                ):
                    sessions.abort(session, sessions.transactions[session].id)
                if previous_latest is None:
                    sessions.latest.pop(session, None)
                else:
                    sessions.latest[session] = previous_latest
                referenced = set(sessions.sessions.values()) | {
                    t.candidate for t in sessions.transactions.values()
                }
                for handle in set(sessions.states.records) - records - referenced:
                    sessions.states.reclaimer.retire(handle)
                # A rejected allocation may consume a different number of IDs.
                # Keep the next logical handle identical across replica ranks.
                counters = torch.tensor(
                    [sessions.states._next_state_id, sessions._next_incarnation],
                    dtype=torch.int64,
                )
                dist.all_reduce(counters, op=dist.ReduceOp.MAX, group=ranks.group)
                sessions.states._next_state_id, sessions._next_incarnation = (
                    counters.tolist()
                )

        before = controller.state_signature(session)

        def execute():
            if envelope["action"] == "create":
                # The journal makes the incarnation fence survive a restart: a
                # create from an older epoch is retired during recovery even
                # though the new process never saw that session.
                ranks.decide(
                    "create",
                    session=session,
                    payload={"incarnation": envelope.get("incarnation")},
                )
            value = controller.dispatch(envelope)
            scheduler.forward_stream.synchronize()
            return value

        def logical_result(value):
            # Token allocator and native KV diagnostics are rank-local.
            return {
                k: v for k, v in value.items() if k not in {"native_kv_capacity", "kv"}
            }

        return ranks.run(
            envelope["action"],
            execute,
            signature=logical_result,
            mutating=envelope["action"] not in {"status", "export", "metrics"},
            rollback=rollback if envelope["action"] in {"create", "begin"} else None,
            unchanged=lambda: controller.state_signature(session) == before,
        )
