"""Controlled multi-user memory reads and commits through the native HTTP API."""

import argparse
import json
import math
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from memt_stack.inference.client import MemTSession
from memt_stack.inference.client.options import (
    add_connection_arguments,
    load_format,
    make_client,
    resolve_connection,
)


def build_tasks(users, rounds, write_ratio, order, seed):
    rng = random.Random(seed)
    count = users * rounds
    writes = set(rng.sample(range(count), round(count * write_ratio)))
    tasks = [
        {
            "user": user,
            "turn": turn,
            "operation": "write" if user * rounds + turn in writes else "read",
        }
        for user in range(users)
        for turn in range(rounds)
    ]
    if order == "round-robin":
        tasks.sort(key=lambda task: (task["turn"], task["user"]))
    elif order == "random":
        rng.shuffle(tasks)
    return tasks


def statistics(records):
    successful = [row["latency_ms"] for row in records if row["ok"]]
    successful.sort()

    def percentile(q):
        if not successful:
            return None
        position = (len(successful) - 1) * q
        lo, hi = math.floor(position), math.ceil(position)
        return successful[lo] + (successful[hi] - successful[lo]) * (position - lo)

    return {
        "requests": len(records),
        "succeeded": len(successful),
        "failed": len(records) - len(successful),
        "mean_ms": sum(successful) / len(successful) if successful else None,
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
    }


def recall_statistics(records):
    probes = [row for row in records if "recall_correct" in row]
    return {
        "probes": len(probes),
        "correct": sum(row["recall_correct"] for row in probes),
        "accuracy": sum(row["recall_correct"] for row in probes) / len(probes)
        if probes
        else None,
        "incomplete": sum(not row["completed"] for row in probes),
        "answers_containing_other_user_codes": sum(
            bool(row["other_user_codes"]) for row in probes
        ),
    }


def read_memory(session, question, args):
    # Use a single fresh prompt every time. session.chat() would retain prior
    # uncommitted Q/A turns, confounding memory recall with transcript recall.
    turn = SimpleNamespace(
        messages=[{"role": "user", "content": question}], thinking=args.thinking
    )
    prompt = session.chat_format.query([turn], has_memory=True)
    with session.client.lease(session.id) as lease:
        result = session.client.query(
            session.id,
            prompt,
            lease=lease,
            max_new_tokens=args.max_new_tokens,
            sampling={"temperature": args.temperature},
        )
    ids = result["output_ids"]
    completed = (
        result["meta_info"]["finish_reason"]["type"] == "stop"
        and bool(ids)
        and ids[-1] in session.chat_format.eos_token_ids
    )
    answer, _, _ = session.parser.parse(ids, prompt, thinking=args.thinking, tools=None)
    return {
        "answer": answer,
        "completed": completed,
        "input_tokens": len(prompt),
        "output_tokens": len(ids),
    }


def score_recall(result, user, codes):
    # Exact numeric-token match, not a substring match. This is a synthetic
    # recall check, not proof of tensor isolation or a replacement for a benchmark.
    found = set(re.findall(r"(?<![0-9])[0-9]{8}(?![0-9])", result["answer"]))
    return {
        **result,
        "recall_correct": result["completed"] and found == {codes[user]},
        "other_user_codes": sorted(found & (set(codes) - {codes[user]})),
    }


def dispatch(tasks, concurrency, operation, records=None):
    """Bound outstanding work and allow at most one request per user."""
    pending = list(tasks)
    active = {}
    busy_users = set()
    if records is None:
        records = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        while pending or active:
            while len(active) < concurrency:
                index = next(
                    (
                        i
                        for i, task in enumerate(pending)
                        if task["user"] not in busy_users
                    ),
                    None,
                )
                if index is None:
                    break
                task = pending.pop(index)
                busy_users.add(task["user"])
                future = executor.submit(operation, task)
                active[future] = task["user"]
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                busy_users.remove(active.pop(future))
                records.append(future.result())
    return sorted(records, key=lambda row: row["started_ms"])


def run(args):
    report = {
        "schema": "memt-multiuser-v1",
        "status": "setup",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "records": [],
        "baseline": [],
        "after": [],
        "cleanup_errors": [],
        "measurement": "Client HTTP latency including lease/control acknowledgements; closed-loop bounded concurrency; successful requests only in latency percentiles. No GPU kernel timing.",
    }
    sessions = []
    # Randomness controls the workload and synthetic user facts, not GPU math.
    rng = random.Random(args.seed)
    codes = [str(code) for code in rng.sample(range(10000000, 100000000), args.users)]
    question = "我在记忆中保存的八位数字代号是什么？只回答八位数字，不要解释。"
    documents = [
        f"请记住：我的八位数字代号是 {code}。" * args.write_repeats for code in codes
    ]
    report["user_codes"] = dict(enumerate(codes))
    try:
        formatting, parser = load_format(args)
        connection = make_client(args)
        report["server_identity"] = connection._http("/memt/identity", None)
        report["capabilities"] = connection.capabilities()
        for user in range(args.users):
            session = MemTSession(
                make_client(args), formatting, parser, user_id=f"u{user}"
            )
            sessions.append(session)
            session.set_memory_read(args.memory_read == "on")
        report["sessions"] = [session.id for session in sessions]
        # Setup is serial and excluded from measurements. Capacity failures
        # occur before any initial memory writes; only our own sessions close.
        for user, session in enumerate(sessions):
            session.ingest(documents[user])
            for _ in range(args.warmup):
                read_memory(session, question, args)
            report["baseline"].append(
                {
                    "user": user,
                    **score_recall(read_memory(session, question, args), user, codes),
                }
            )

        phase_start = time.perf_counter()

        def operation(task):
            user = task["user"]
            started = time.perf_counter()
            row = {**task, "started_ms": (started - phase_start) * 1000}
            session = sessions[user]
            try:
                if session.uncertain:
                    raise RuntimeError(
                        "Previous request left this user's state uncertain; not replaying"
                    )
                if task["operation"] == "write":
                    session.ingest(documents[user])
                    row["input_tokens"] = len(
                        formatting.document(documents[user], has_memory=True)
                    )
                    row["committed"] = True
                else:
                    row.update(
                        score_recall(read_memory(session, question, args), user, codes)
                    )
                row["ok"] = True
            except Exception as error:
                uncertain = bool(
                    getattr(error, "uncertain", False)
                ) or session.client.has_unreleased_lease(session.id)
                session.uncertain |= uncertain
                row.update(ok=False, error=str(error), uncertain=uncertain)
            row["latency_ms"] = (time.perf_counter() - started) * 1000
            return row

        tasks = build_tasks(
            args.users, args.rounds, args.write_ratio, args.order, args.seed
        )
        report["records"] = dispatch(
            tasks, args.concurrency, operation, report["records"]
        )
        elapsed = time.perf_counter() - phase_start
        records = report["records"]
        report["summary"] = {
            "elapsed_seconds": elapsed,
            "successful_requests_per_second": sum(row["ok"] for row in records)
            / elapsed,
            "read": statistics([row for row in records if row["operation"] == "read"]),
            "write": statistics(
                [row for row in records if row["operation"] == "write"]
            ),
            "per_user": {
                user: {
                    "all": statistics([row for row in records if row["user"] == user]),
                    "read": statistics(
                        [
                            row
                            for row in records
                            if row["user"] == user and row["operation"] == "read"
                        ]
                    ),
                    "write": statistics(
                        [
                            row
                            for row in records
                            if row["user"] == user and row["operation"] == "write"
                        ]
                    ),
                    "recall": recall_statistics(
                        [row for row in records if row["user"] == user]
                    ),
                }
                for user in range(args.users)
            },
            "actual_write_ratio": sum(row["operation"] == "write" for row in records)
            / len(records),
        }
        for user, session in enumerate(sessions):
            if session.uncertain:
                report["after"].append(
                    {"user": user, "error": "State uncertain; probe skipped"}
                )
                continue
            try:
                report["after"].append(
                    {
                        "user": user,
                        **score_recall(
                            read_memory(session, question, args), user, codes
                        ),
                    }
                )
            except Exception as error:
                report["after"].append({"user": user, "error": str(error)})
        report["summary"]["recall"] = {
            "baseline": recall_statistics(report["baseline"]),
            "workload": recall_statistics(records),
            "after": recall_statistics(report["after"]),
        }
        report["status"] = (
            "completed"
            if all(row["ok"] for row in records)
            and all("error" not in row for row in report["after"])
            else "completed_with_errors"
        )
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by user")
    except Exception as error:
        report.update(status="failed", error=str(error))
    finally:
        for session in reversed(sessions):
            try:
                session.close()
            except Exception as error:
                report["cleanup_errors"].append(
                    {"session": session.id, "error": str(error)}
                )
        if report["cleanup_errors"]:
            report["status"] = "failed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_connection_arguments(parser)
    parser.add_argument(
        "--users",
        type=int,
        default=2,
        help="Simultaneously resident independent memory sessions",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Maximum outstanding requests"
    )
    parser.add_argument(
        "--rounds", type=int, default=10, help="Measured operations per user"
    )
    parser.add_argument(
        "--write-ratio",
        type=float,
        default=0.0,
        help="Commit fraction of measured operations, in [0, 1]",
    )
    parser.add_argument(
        "--order", choices=("grouped", "round-robin", "random"), default="round-robin"
    )
    parser.add_argument(
        "--write-repeats",
        type=int,
        default=1,
        help="Repetitions of the user's fact per commit",
    )
    parser.add_argument(
        "--warmup", type=int, default=1, help="Untimed warmup reads per user"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / f"multiuser-{uuid4().hex[:12]}.json",
    )
    args = resolve_connection(parser.parse_args(argv), parser)
    if args.users < 1 or args.rounds < 1 or not 1 <= args.concurrency <= args.users:
        parser.error(
            "users/rounds must be positive; concurrency must be between 1 and users"
        )
    if not 0 <= args.write_ratio <= 1 or args.write_repeats < 1 or args.warmup < 0:
        parser.error(
            "write-ratio must be in [0, 1]; write-repeats positive; warmup nonnegative"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the destination before running; never overwrite an earlier run.
    with args.output.open("x") as output:
        report = run(args)
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "status": report["status"],
                "summary": report.get("summary"),
                "error": report.get("error"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
