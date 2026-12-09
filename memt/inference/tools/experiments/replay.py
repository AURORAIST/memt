"""Drive concurrent multi-turn sessions against a live server."""

import threading
import time
import uuid

from memt_stack.inference.protocol import PrefixDigest

from .common import Client, acquire_with_retry, create_with_retry, error_text


def _record(
    results,
    session,
    step,
    status,
    latency_ms,
    body,
    *,
    create_body=None,
    create_ms=None,
    error=None,
    sent_tokens=None,
    delta=False,
):
    meta = (body or {}).get("meta_info") or {}
    memt_kv = (body or {}).get("memt_kv") or {}
    results.append(
        {
            "session": session,
            "step": step,
            "status": status,
            "latency_ms": latency_ms,
            "sent_tokens": sent_tokens,
            "delta": delta,
            "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"),
            "output_tokens": meta.get("completion_tokens"),
            "output_ids": (body or {}).get("output_ids"),
            "restored": (create_body or {}).get("restored"),
            "restored_kv": (create_body or {}).get("restored_kv"),
            "retain_kv": (create_body or {}).get("retain_kv"),
            "degraded": (create_body or {}).get("degraded"),
            "evicted": len((create_body or {}).get("evicted") or []),
            "create_ms": create_ms,
            "kv_cached_tokens": memt_kv.get("cached_tokens"),
            "memt_kv": memt_kv or None,
            "error": error,
        }
    )


def _session_worker(
    client,
    spec,
    start,
    results,
    retain_kv,
    greedy,
    max_new_tokens,
    commit_memory=False,
    kv_adaptive=False,
    use_delta=True,
):
    session = spec["id"]
    steps = [spec["prompt"]] + list(spec.get("steps") or [])
    created = False
    # ``kv`` keeps a native prefix; ``memory`` only sends the new tokens and
    # relies on committed memory carrying the conversation; ``replay`` resends
    # the full history when no committed memory exists. Starting in ``memory``
    # would silently drop the prefix of an uncommitted session, so a create
    # decides between memory and replay from the snapshot it restored.
    mode = "kv" if retain_kv else "replay"
    history = []
    digest = PrefixDigest()
    # Whether the native session already holds ``history``. A create reopens it,
    # so the next query must carry or reconstruct the prefix.
    primed = False
    kv_released = False
    # A session lease can span turns. Holding it removes an acquire round trip
    # (and its liveness fence) from every steady-state turn; it is re-acquired
    # only after a create, which replaces the worker-side session.
    lease = None
    start.wait()
    try:
        for step_index, tokens in enumerate(steps):
            if step_index and spec.get("think_ms"):
                time.sleep(float(spec["think_ms"]) / 1000.0)
            create_body = None
            create_ms = None
            while True:
                if not created:
                    started = time.perf_counter()
                    status, create_body = create_with_retry(
                        client, session, retain_kv=(mode == "kv")
                    )
                    create_ms = (time.perf_counter() - started) * 1000.0
                    if status != 200:
                        _record(
                            results, session, step_index, status, 0.0, None,
                            create_body=create_body, create_ms=create_ms,
                            error="create: " + error_text(create_body),
                        )
                        return
                    created = True
                    primed = False
                    # The create replaced the worker-side session, so any lease
                    # from before it no longer names this session.
                    lease = None
                    if mode != "kv":
                        # Only a snapshot with published memory can carry the
                        # conversation; otherwise the full history must be resent.
                        mode = "memory" if create_body.get("has_memory") else "replay"
                    if (
                        kv_adaptive
                        and mode == "kv"
                        and create_body.get("restored")
                        and not create_body.get("restored_kv")
                        and create_body.get("retain_kv") is False
                    ):
                        # Dropping KV is only free when the memory snapshot
                        # carries the conversation. Without committed memory the
                        # client must replay the full history.
                        mode = "memory" if create_body.get("has_memory") else "replay"
                if lease is not None:
                    break
                status, lease_body = acquire_with_retry(client, session)
                if status == 200:
                    lease = lease_body["lease"]
                    break
                if "unknown session" in error_text(lease_body).lower():
                    created = False
                    lease = None
                    continue
                _record(
                    results, session, step_index, status, 0.0, None,
                    create_body=create_body, create_ms=create_ms,
                    error="acquire: " + error_text(lease_body),
                )
                return
            # A primed retained session only needs its new tokens plus a proof
            # that both sides agree on the prefix. Anything else must send the
            # full acknowledged history so the native session can adopt it.
            delta = use_delta and mode == "kv" and primed and bool(history)
            if delta:
                input_ids = list(tokens)
                append = {
                    "context_len": len(history),
                    "prefix_hash": digest.hexdigest(),
                }
            elif mode in ("kv", "replay"):
                # ``replay`` has no KV and no committed memory: the full
                # conversation is the only correct prompt.
                input_ids = history + list(tokens)
                append = None
            else:
                input_ids = list(tokens)
                append = None
            started = time.perf_counter()
            status, body = client.generate(
                session,
                input_ids,
                lease=lease,
                max_new_tokens=min(
                    max_new_tokens, spec.get("max_new_tokens") or max_new_tokens
                ),
                greedy=greedy,
                append=append,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            if (
                status != 200
                and append is not None
                and "prefix mismatch" in error_text(body).lower()
            ):
                # The service no longer holds this prefix (pruned, restarted or
                # superseded). Fall back once to a full replay on the same lease.
                delta = False
                append = None
                input_ids = history + list(tokens)
                started = time.perf_counter()
                status, body = client.generate(
                    session,
                    input_ids,
                    lease=lease,
                    max_new_tokens=min(
                        max_new_tokens, spec.get("max_new_tokens") or max_new_tokens
                    ),
                    greedy=greedy,
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
            if status != 200:
                _record(
                    results, session, step_index, status, latency_ms, body,
                    create_body=create_body, create_ms=create_ms,
                    error=error_text(body), sent_tokens=len(input_ids), delta=delta,
                )
                return
            output = list(body.get("output_ids") or [])
            commit_status = None
            commit_error = None
            # ``every`` checkpoints each turn; ``first`` checkpoints the episode
            # once and reuses memory afterwards, which is the intended agent
            # pattern and keeps the commit protocol out of the steady state.
            commit_now = commit_memory not in (False, None, "none") and (
                commit_memory in (True, "every") or step_index == 0
            )
            if commit_now:
                transaction = uuid.uuid4().hex
                begin_status = 0
                for attempt in range(1200):
                    begin_status, begin_body = client.begin(session, lease, transaction)
                    if begin_status == 200:
                        break
                    if "capacity exhausted" in error_text(begin_body).lower():
                        time.sleep(min(0.05, 0.004 * (attempt + 1)))
                        continue
                    break
                if begin_status != 200:
                    commit_status = begin_status
                    commit_error = begin_body
                else:
                    # Commit this turn's Q/A pair; earlier context lives in memory.
                    commit_status, commit_error = client.commit(
                        session, lease, transaction, list(tokens) + output
                    )
                    if commit_status == 200:
                        publish_status, publish_body = client.publish(
                            session, lease, transaction
                        )
                        if publish_status != 200:
                            commit_status = publish_status
                            commit_error = publish_body
                        elif kv_adaptive and mode == "kv" and not kv_released:
                            # Memory now carries the conversation; keeping KV
                            # would only force a full replay after each publish.
                            release_status, _ = client.release_kv(session, lease)
                            if release_status == 200:
                                kv_released = True
                                mode = "memory"
                    else:
                        client.control(
                            "abort", session, transaction=transaction, lease=lease
                        )
            _record(
                results, session, step_index, commit_status or 200, latency_ms, body,
                create_body=create_body, create_ms=create_ms,
                error=None if commit_status in (None, 200) else error_text(commit_error),
                sent_tokens=len(input_ids), delta=delta,
            )
            if commit_status not in (None, 200):
                return
            if commit_now and mode != "kv":
                # Publishing made the conversation durable in memory, so later
                # turns may send only their new tokens.
                mode = "memory"
            if mode in ("kv", "replay"):
                history.extend(tokens)
                history.extend(output)
                digest.update(tokens)
                digest.update(output)
            primed = True
    finally:
        if lease is not None:
            client.release(session, lease)


def run_replay(
    port,
    specs,
    *,
    retain_kv=True,
    greedy=True,
    max_new_tokens=8,
    timeout=300.0,
    commit_memory=False,
    kv_adaptive=False,
    use_delta=True,
):
    """Run every session to completion in its own thread; return request records."""
    results = []
    start = threading.Event()
    threads = [
        threading.Thread(
            target=_session_worker,
            args=(
                Client(port, timeout=timeout),
                spec,
                start,
                results,
                retain_kv,
                greedy,
                max_new_tokens,
                commit_memory,
                kv_adaptive,
                use_delta,
            ),
            daemon=True,
        )
        for spec in specs
    ]
    for thread in threads:
        thread.start()
    started = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    return results, elapsed


def _native_worker(client, spec, start, results, max_new_tokens):
    session = spec["id"]
    steps = [spec["prompt"]] + list(spec.get("steps") or [])
    history = []
    start.wait()
    for step_index, tokens in enumerate(steps):
        if step_index and spec.get("think_ms"):
            time.sleep(float(spec["think_ms"]) / 1000.0)
        history.extend(tokens)
        started = time.perf_counter()
        status, body = client.generate_native(
            history,
            max_new_tokens=min(max_new_tokens, spec.get("max_new_tokens") or max_new_tokens),
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        meta = (body or {}).get("meta_info") or {}
        results.append(
            {
                "session": session,
                "step": step_index,
                "status": status,
                "latency_ms": latency_ms,
                "sent_tokens": len(history),
                "delta": False,
                "prompt_tokens": meta.get("prompt_tokens"),
                "cached_tokens": meta.get("cached_tokens"),
                "output_tokens": meta.get("completion_tokens"),
                "output_ids": (body or {}).get("output_ids"),
                "restored": None,
                "restored_kv": None,
                "evicted": 0,
                "create_ms": None,
                "kv_cached_tokens": None,
                "error": None if status == 200 else error_text(body),
            }
        )
        if status != 200:
            return
        history.extend(body.get("output_ids") or [])


def run_native_replay(port, specs, *, max_new_tokens=8, timeout=300.0):
    """Stateless replay: resend the whole history each turn (HiCache-style)."""
    results = []
    start = threading.Event()
    threads = [
        threading.Thread(
            target=_native_worker,
            args=(Client(port, timeout=timeout), spec, start, results, max_new_tokens),
            daemon=True,
        )
        for spec in specs
    ]
    for thread in threads:
        thread.start()
    started = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    return results, elapsed
