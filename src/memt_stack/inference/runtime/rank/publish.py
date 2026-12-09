"""Two-phase publication on the attention TP group owning the transaction."""

from memt_stack.inference.runtime.session.kv import reset_kv


def publish_transaction(runtime, scheduler, envelope):
    sessions = runtime.worker_sessions
    session = envelope["session"]
    memory_read = envelope.get("memory_read")
    txn = envelope["transaction"]
    ranks = runtime.ranks
    ranks.ensure_ready("publish")
    prepared = ranks.run(
        "prepare publish",
        lambda: sessions.prepare_publish(session, txn),
        signature=lambda value: (
            session,
            txn,
            memory_read,
            session in runtime.kv_sessions,
            value,
        ),
    )
    if prepared[0] != "published":
        # A retried publication is already decided: journaling it again would
        # claim a second publication of the same transaction. The retry still
        # runs the idempotent KV reset and attribute update below.
        ranks.decide(
            "publish",
            session=session,
            transaction=txn,
            payload=sessions.publish_decision(session, txn),
        )
    if session in runtime.kv_sessions:
        ranks.run(
            "reset published KV", lambda: reset_kv(scheduler, session), mutating=True
        )

    def commit():
        old = sessions.commit_publish(session, txn)
        if memory_read is not None:
            sessions.set_memory_read(session, memory_read)
        return old

    old = ranks.run("commit publish", commit, decided=True)
    if old is not None:
        # Cleanup is retried independently after the global publication decision.
        sessions.states.reclaimer.retired.add(old)
        sessions.states.reclaimer.poll()
