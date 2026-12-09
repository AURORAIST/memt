"""Logical agreement keys and coordinated cleanup for a failed writer step."""


def admission_signature(runtime, plan, graph):
    sessions = runtime.worker_sessions
    samples = []
    for sample in plan.samples:
        request = sample.request
        transaction = None
        if request.operation == "commit":
            txn = sessions.transactions[request.session]
            transaction = (
                txn.id,
                txn.base_version,
                sessions.requests[request.rid].receipt,
            )
        samples.append(
            (
                request.rid,
                sessions.incarnations[request.session],
                sessions.published_generations[request.session],
                sample.start,
                sample.stop,
                sample.prefix_length,
                sample.decode,
                sessions.memory_read[request.session],
                runtime._resolved_states[request.rid].handle.state_id,
                runtime._resolved_states[request.rid].content_version,
                transaction,
            )
        )
    return graph, plan.token_count, samples


def abort_failed_commits(runtime, transactions):
    runtime.residency.drain()
    for session, transaction in transactions:
        runtime.worker_sessions.abort(session, transaction)
