"""End-to-end MemT contract checks against a live server.

The checks assert the invariants this runtime actually guarantees:

* a delta continuation equals the same conversation sent as full history
  through another session (both use native KV, same memory, same prompt);
* an evicted session restores memory and KV, and its next delta turn matches a
  control session that was never evicted;
* memory-only replay equals a stateless full-history run;
* commit/publish succeeds and leaves memory readable;
* a published memory snapshot restores after a worker restart and reproduces
  the same continuation;
* a KV skip marker written before a worker restart still downgrades the
  restored session to memory-only after that restart.

Exact equality against a *stateless* run is not asserted for KV sessions:
reusing KV changes attention batch shapes, so greedy sampling can flip a
near-tie token without a bug.

Usage:
    PYTHONPATH=$PWD python -m tools.experiments.verify --context 2048
    PYTHONPATH=$PWD python -m tools.experiments.verify --no-lazy-prepare
"""

import argparse
import sys
import uuid

from memt_stack.inference.protocol import PrefixDigest

from .common import (
    DEFAULT_MODEL,
    Client,
    Server,
    acquire_with_retry,
    create_with_retry,
    warmup,
)
from .workloads import token_ids

NEW_TOKENS = 8


def _tokens(client, session, lease, prompt, append=None):
    status, body = client.generate(
        session,
        prompt,
        lease=lease,
        max_new_tokens=NEW_TOKENS,
        greedy=True,
        ignore_eos=False,
        append=append,
    )
    if status != 200:
        raise AssertionError(f"generate failed: {status} {body}")
    return list(body.get("output_ids") or []), body.get("meta_info") or {}


def _reference(client, prompt):
    status, body = client.generate_native(
        prompt, max_new_tokens=NEW_TOKENS, ignore_eos=False
    )
    if status != 200:
        raise AssertionError(f"reference failed: {status} {body}")
    return list(body.get("output_ids") or [])


def _digest(prompt, output):
    digest = PrefixDigest()
    digest.update(prompt)
    digest.update(output)
    return digest


def _append(digest, history):
    return {"context_len": len(history), "prefix_hash": digest.hexdigest()}


def _open(client, session, retain_kv=True):
    status, body = create_with_retry(client, session, retain_kv=retain_kv)
    if status != 200:
        raise AssertionError(f"create failed: {status} {body}")
    status, lease_body = acquire_with_retry(client, session)
    if status != 200:
        raise AssertionError(f"acquire failed: {status} {lease_body}")
    return lease_body["lease"], body


def _first_turn(client, session, prompt, retain_kv=True):
    lease, created = _open(client, session, retain_kv)
    first, _ = _tokens(client, session, lease, prompt)
    return lease, created, first


def check_delta(client, context):
    prompt = token_ids(context, 11)
    tail = token_ids(64, 12)
    outputs = {}
    for form, session in (("delta", "verify-delta-a"), ("full", "verify-delta-b")):
        lease, _, first = _first_turn(client, session, prompt)
        history = prompt + first
        if form == "delta":
            output, _ = _tokens(
                client,
                session,
                lease,
                tail,
                append=_append(_digest(prompt, first), history),
            )
        else:
            output, _ = _tokens(client, session, lease, history + tail)
        outputs[form] = output
        client.release(session, lease)
    if outputs["delta"] != outputs["full"]:
        raise AssertionError(
            f"delta {outputs['delta']} != full-history {outputs['full']}"
        )


def check_restore(client, context):
    prompt = token_ids(context, 21)
    tail = token_ids(64, 22)
    session = "verify-restore"
    lease, _, first = _first_turn(client, session, prompt)
    history = prompt + first
    digest = _digest(prompt, first)
    client.release(session, lease)
    status, body = client.evict(session)
    if status != 200:
        raise AssertionError(f"evict failed: {status} {body}")
    lease, created = _open(client, session)
    if not created.get("restored_kv"):
        raise AssertionError(f"KV was not restored: {created}")
    restored, meta = _tokens(
        client, session, lease, tail, append=_append(digest, history)
    )
    cached = int(meta.get("cached_tokens") or 0)
    if cached < len(history) - 2:
        raise AssertionError(
            f"restored turn only cached {cached} of {len(history)} prefix tokens"
        )
    # Control: same conversation in a session that was never evicted.
    control = "verify-restore-control"
    control_lease, _, control_first = _first_turn(client, control, prompt)
    if control_first != first:
        raise AssertionError("two identical sessions produced different first turns")
    expected, _ = _tokens(client, control, control_lease, history + tail)
    if restored != expected:
        raise AssertionError(f"restored {restored} != control {expected}")
    client.release(session, lease)
    client.release(control, control_lease)


def check_memory_only(client, context):
    session = "verify-memory"
    prompt = token_ids(context, 31)
    lease, _, first = _first_turn(client, session, prompt, retain_kv=False)
    history = prompt + first
    tail = token_ids(64, 32)
    continued, _ = _tokens(client, session, lease, history + tail)
    reference = _reference(client, history + tail)
    if continued != reference:
        raise AssertionError(f"replay {continued} != stateless {reference}")
    client.release(session, lease)


def _commit(client, session, lease, history):
    transaction = uuid.uuid4().hex
    for name, call in (
        ("begin", lambda: client.begin(session, lease, transaction)),
        ("commit", lambda: client.commit(session, lease, transaction, history)),
        ("publish", lambda: client.publish(session, lease, transaction)),
    ):
        status, body = call()
        if status != 200:
            raise AssertionError(f"{name} failed: {status} {body}")


def check_commit(client, context):
    session = "verify-commit"
    prompt = token_ids(context, 41)
    lease, _, first = _first_turn(client, session, prompt, retain_kv=False)
    history = prompt + first
    _commit(client, session, lease, history)
    status, body = client.control("status", session, lease=lease)
    if status != 200 or not body.get("has_memory"):
        raise AssertionError(f"published memory is not readable: {status} {body}")
    tail = token_ids(64, 42)
    continued, _ = _tokens(client, session, lease, tail)
    if len(continued) != NEW_TOKENS:
        raise AssertionError(f"post-commit turn returned {len(continued)} tokens")
    client.release(session, lease)


def _memory_state(client, session, lease):
    status, body = client.control("status", session, lease=lease)
    if status != 200:
        raise AssertionError(f"status failed: {status} {body}")
    return body


def check_memory_restart(server, context):
    """A published memory snapshot survives a worker restart.

    The snapshot is the durable form of a session, so a restarted worker must
    rebuild the same latent state and reproduce the continuation of the session
    that was restored just before the restart.
    """
    client = Client(server.port)
    session = "verify-memory-restart"
    prompt = token_ids(context, 61)
    tail = token_ids(64, 62)

    lease, created, first = _first_turn(client, session, prompt, retain_kv=False)
    if created.get("restored"):
        raise AssertionError(f"unexpected restore before eviction: {created}")
    history = prompt + first
    _commit(client, session, lease, history)
    client.release(session, lease)
    status, body = client.evict(session)
    if status != 200:
        raise AssertionError(f"evict failed: {status} {body}")
    snapshot = server.state_dir.resolve() / f"{session}.safetensors"
    if not snapshot.is_file():
        raise AssertionError("evicted memory snapshot was not written")

    # In-process restore first: its continuation is the reference the restarted
    # worker has to reproduce from the same snapshot.
    lease, created = _open(client, session, retain_kv=False)
    if not created.get("restored"):
        raise AssertionError(f"memory snapshot was not restored: {created}")
    if not _memory_state(client, session, lease).get("has_memory"):
        raise AssertionError("restored session reports no memory")
    expected, _ = _tokens(client, session, lease, tail)
    client.release(session, lease)

    server.restart()
    client = Client(server.port)
    lease, created = _open(client, session, retain_kv=False)
    if not created.get("restored"):
        raise AssertionError(f"memory snapshot did not survive restart: {created}")
    if not _memory_state(client, session, lease).get("has_memory"):
        raise AssertionError("restarted session reports no memory")
    continued, _ = _tokens(client, session, lease, tail)
    client.release(session, lease)
    if continued != expected:
        raise AssertionError(f"restarted {continued} != restored {expected}")


def check_restart(server, context):
    """A pre-restart KV skip still degrades the restored session.

    The in-process skip set dies with the worker, so only the on-disk marker can
    stop a restarted worker from expecting a KV prefix whose copy was discarded.
    A one-token hard cap makes the eviction skip KV deterministically; the cap is
    read per eviction, so the restarted process must carry it. Then a second
    restart proves the marker, not the in-process set, drives the restore.
    """
    client = Client(server.port)
    session = "verify-restart"
    prompt = token_ids(context, 51)
    tail = token_ids(64, 52)

    server.env["MEMT_KV_RETAIN_MAX_TOKENS"] = "1"
    server.restart()
    client = Client(server.port)
    lease, created, first = _first_turn(client, session, prompt)
    if created.get("restored"):
        raise AssertionError(f"unexpected restore before eviction: {created}")
    history = prompt + first
    client.release(session, lease)
    status, body = client.evict(session)
    if status != 200:
        raise AssertionError(f"evict failed: {status} {body}")
    root = server.state_dir.resolve()
    snapshot = root / f"{session}.safetensors"
    marker = root / "kv" / "rank-0" / f"{session}.dropped"
    # An explicit evict writes its memory snapshot synchronously, so both the
    # snapshot and the marker must already be durable here.
    if not snapshot.is_file():
        raise AssertionError("evicted memory snapshot was not written")
    if not marker.is_file():
        raise AssertionError("KV skip marker was not written for the eviction")

    # The restart is what makes this check meaningful: an empty in-process set
    # must fall back to the sidecar instead of expecting a prefix.
    server.restart()
    client = Client(server.port)
    lease, created = _open(client, session)
    if not created.get("restored") or not created.get("degraded"):
        raise AssertionError(f"KV skip did not survive restart: {created}")
    if created.get("retain_kv") or created.get("restored_kv"):
        raise AssertionError(f"degraded session still expects KV: {created}")
    if marker.is_file():
        raise AssertionError("KV skip marker was not consumed by the restore")
    if (root / "kv" / "rank-0" / f"{session}.kv").is_file():
        raise AssertionError("a dropped KV copy is still on disk")
    status, body = client.control("status", session, lease=lease)
    if status != 200 or body.get("has_memory"):
        raise AssertionError(f"unexpected memory state: {status} {body}")
    # No published memory here, so the client replays the acknowledged prefix.
    continued, _ = _tokens(client, session, lease, history + tail)
    client.release(session, lease)
    reference = _reference(client, history + tail)
    if continued != reference:
        raise AssertionError(f"degraded replay {continued} != stateless {reference}")


CHECKS = (
    ("delta continuation", check_delta),
    ("KV restore after eviction", check_restore),
    ("memory-only replay", check_memory_only),
    ("commit and publish", check_commit),
)

RESTART_CHECKS = (
    ("restart recovery: memory snapshot", check_memory_restart),
    ("restart recovery: KV skip marker", check_restart),
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.45)
    parser.add_argument(
        "--lazy-prepare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Register a query on its first forward (default). "
        "--no-lazy-prepare exercises the explicit prepare/fence fallback.",
    )
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    extra_args = [
        "--random-seed",
        "42",
        "--max-prefill-tokens",
        "32768",
        "--mem-fraction-static",
        str(args.mem_fraction_static),
    ]
    if not args.lazy_prepare:
        extra_args.append("--no-lazy-prepare")
    server = Server(
        model=args.model,
        capacity=4,
        commits=2,
        env={"MEMT_SNAPSHOT_RETENTION": "0", "MEMT_KV_RETAIN_MAX_TOKENS": "0"},
        extra_args=extra_args,
    )
    failures = 0
    try:
        server.start()
        warmup(server.port)
        client = Client(server.port)
        for name, check in CHECKS:
            try:
                check(client, args.context)
            except AssertionError as error:
                failures += 1
                print(f"FAIL {name}: {error}")
            else:
                print(f"PASS {name}")
        # These run last: each restarts the server, and the KV-skip check also
        # pins the retention cap for the rest of the process.
        for name, check in RESTART_CHECKS:
            try:
                check(server, args.context)
            except AssertionError as error:
                failures += 1
                print(f"FAIL {name}: {error}")
            else:
                print(f"PASS {name}")
    finally:
        server.stop()
        if not args.keep:
            server.cleanup()
    if failures:
        print(f"{failures} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
