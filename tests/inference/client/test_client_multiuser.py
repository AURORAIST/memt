"""Connection precedence, persistent user memory and experiment controls."""

import argparse
import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from memt_stack.inference.client.__main__ import interact
from memt_stack.inference.client.multiuser import (
    build_tasks,
    dispatch,
    run,
    score_recall,
    statistics,
)
from memt_stack.inference.client.options import add_connection_arguments, resolve_connection
from memt_stack.inference.client.users import UserMemory


class ConnectionTests(unittest.TestCase):
    def test_profile_relative_paths_and_override_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(
                json.dumps(
                    {
                        "profiles": {
                            "test": {
                                "url": "http://profile:30000",
                                "model": "memt-qwen35-adapted",
                                "tokenizer": "tokenizer",
                            }
                        }
                    }
                )
            )
            parser = argparse.ArgumentParser()
            add_connection_arguments(parser)
            with patch.dict("os.environ", {"MEMT_URL": "http://environment:30000"}):
                args = resolve_connection(
                    parser.parse_args(["--config", str(path), "--profile", "test"]),
                    parser,
                )
                self.assertEqual(args.url, "http://environment:30000")
                self.assertEqual(args.tokenizer, str(Path(directory) / "tokenizer"))
                args = resolve_connection(
                    parser.parse_args(
                        [
                            "--config",
                            str(path),
                            "--profile",
                            "test",
                            "--url",
                            "http://cli:30000/",
                        ]
                    ),
                    parser,
                )
                self.assertEqual(args.url, "http://cli:30000")

    def test_invalid_profile_and_values_fail_before_loading_models(self):
        parser = argparse.ArgumentParser()
        add_connection_arguments(parser)
        for extra in (
            ["--profile", "missing"],
            ["--temperature", "nan"],
            ["--chat-template-kwargs", "[]"],
            ["--url", "ftp://host"],
        ):
            with (
                self.subTest(extra=extra),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                resolve_connection(
                    parser.parse_args(
                        ["--tokenizer", "/unused", "--model", "memt-nano", *extra]
                    ),
                    parser,
                )


class UserTests(unittest.TestCase):
    def test_users_servers_and_model_identities_have_separate_pointers(self):
        with tempfile.TemporaryDirectory() as directory:
            alice = UserMemory(directory, "alice", "http://server/", "model1")
            bob = UserMemory(directory, "bob", "http://server", "model1")
            other = UserMemory(directory, "alice", "http://other", "model1")
            model = UserMemory(directory, "alice", "http://server", "model2")
            self.assertEqual(len({user.path for user in (alice, bob, other, model)}), 4)
            with alice.locked():
                session = SimpleNamespace(
                    save_state=lambda: {"path": "confirmed.safetensors"}
                )
                alice.save(session)
                self.assertEqual(alice.snapshot(), "confirmed.safetensors")
                self.assertIsNone(bob.snapshot())
                with self.assertRaisesRegex(ValueError, "already open"):
                    with UserMemory(
                        directory, "alice", "http://server", "model1"
                    ).locked():
                        pass
            self.assertEqual(
                UserMemory(directory, "alice", "http://server", "model1").snapshot(),
                "confirmed.safetensors",
            )

    def test_failed_export_keeps_last_confirmed_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            user = UserMemory(directory, "alice", "http://server", "model")
            with user.locked():
                user.save(
                    SimpleNamespace(save_state=lambda: {"path": "old.safetensors"})
                )

                def fail():
                    raise RuntimeError("Publication unknown")

                with self.assertRaises(RuntimeError):
                    user.save(SimpleNamespace(save_state=fail))
                self.assertEqual(user.snapshot(), "old.safetensors")

    def test_read_only_chat_and_quit_do_not_write_memory(self):
        class Session:
            uncertain = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def set_memory_read(self, enabled):
                pass

            def status(self):
                return {}

            def chat(self, *args, **kwargs):
                return {"memory_updated": False}

        args = SimpleNamespace(
            load_state=None,
            session_id=None,
            memory_read="on",
            user="alice",
            enable_memory=False,
            max_new_tokens=16,
            thinking=False,
            temperature=0,
        )
        user = SimpleNamespace(
            snapshot=lambda: None,
            save=lambda session: self.fail("Read-only turn must not export/commit"),
        )
        with (
            patch("memt_stack.inference.client.__main__.MemTSession", return_value=Session()),
            patch("sys.stdin", io.StringIO("hello\n/quit\n")),
            patch("sys.stdout", io.StringIO()),
        ):
            self.assertEqual(interact(args, None, None, None, user), 0)


class ExperimentTests(unittest.TestCase):
    def test_orders_keep_identical_user_workloads_and_exact_write_count(self):
        plans = [
            build_tasks(4, 10, 0.25, order, 42)
            for order in ("grouped", "round-robin", "random")
        ]

        def canonical(plan):
            return sorted((row["user"], row["turn"], row["operation"]) for row in plan)

        self.assertEqual(canonical(plans[0]), canonical(plans[1]))
        self.assertEqual(canonical(plans[0]), canonical(plans[2]))
        self.assertEqual(sum(row["operation"] == "write" for row in plans[0]), 10)
        self.assertEqual([row["user"] for row in plans[1]][:4], [0, 1, 2, 3])

    def test_dispatch_bounds_concurrency_and_never_overlaps_same_user(self):
        lock = threading.Lock()
        active = set()
        peak = 0

        def operation(task):
            nonlocal peak
            with lock:
                self.assertNotIn(task["user"], active)
                active.add(task["user"])
                peak = max(peak, len(active))
            time.sleep(0.005)
            with lock:
                active.remove(task["user"])
            return {**task, "started_ms": time.perf_counter()}

        rows = dispatch(build_tasks(4, 5, 0.25, "grouped", 42), 2, operation)
        self.assertEqual(len(rows), 20)
        self.assertEqual(peak, 2)

    def test_percentiles_exclude_failed_operations_and_handle_no_reads(self):
        self.assertIsNone(statistics([])["p99_ms"])
        stats = statistics(
            [{"ok": True, "latency_ms": 10}, {"ok": False, "latency_ms": 1000}]
        )
        self.assertEqual(stats["p99_ms"], 10)
        self.assertEqual(stats["failed"], 1)

    def test_recall_excludes_substrings_other_users_and_truncation(self):
        codes = ["12345678", "87654321"]
        self.assertTrue(
            score_recall({"answer": "12345678", "completed": True}, 0, codes)[
                "recall_correct"
            ]
        )
        for answer, completed in (
            ("912345678", True),
            ("12345678 87654321", True),
            ("12345678", False),
        ):
            self.assertFalse(
                score_recall({"answer": answer, "completed": completed}, 0, codes)[
                    "recall_correct"
                ]
            )

    def test_capacity_failure_closes_only_created_sessions(self):
        created = []

        class Session:
            def __init__(self, *args, user_id=None):
                if created:
                    raise RuntimeError("Session capacity exhausted")
                self.id = "experiment-session"
                self.closed = False
                created.append(self)

            def set_memory_read(self, *args):
                pass

            def close(self):
                self.closed = True

            def ingest(self, *args):
                raise AssertionError("No writes before all session slots are acquired")

        connection = SimpleNamespace(_http=lambda *a: {}, capabilities=lambda: {})
        args = SimpleNamespace(users=2, seed=42, write_repeats=1, memory_read="on")
        with (
            patch(
                "memt_stack.inference.client.multiuser.load_format", return_value=(None, None)
            ),
            patch("memt_stack.inference.client.multiuser.make_client", return_value=connection),
            patch("memt_stack.inference.client.multiuser.MemTSession", Session),
        ):
            report = run(args)
        self.assertEqual(report["status"], "failed")
        self.assertIn("capacity exhausted", report["error"])
        self.assertTrue(created[0].closed)
        self.assertEqual(report["records"], [])


if __name__ == "__main__":
    unittest.main()
