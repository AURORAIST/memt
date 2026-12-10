"""Guard configuration, public scoring and multi-user data/state boundaries."""

import csv
import json
import random
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from memt_stack.training.artifacts import read_json
from memt_stack.training.benchmarks import get_benchmark
from memt_stack.training.benchmarks.base import Question, UserHistory
from memt_stack.training.config import load_config
from memt_stack.training.evaluation.native_inference import run
from memt_stack.training.evaluation.score_personamem import paired_responses, score

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PROJECT = REPO_ROOT / "memt"
TRAINING = REPO_ROOT / "src/memt_stack/training"
EVAL_REPO = Path(load_config(PROJECT / "configs/personamem_v2.json")["eval_repo"])
EVAL_REQUIRED = unittest.skipUnless(
    EVAL_REPO.is_dir(), "requires the external OmniMemEval scoring repo"
)


class BenchmarkTests(unittest.TestCase):
    def test_project_configs_share_outputs_and_use_integrated_training(self):
        project = PROJECT
        persona = load_config(project / "configs/personamem_v2.json")
        locomo = load_config(project / "configs/locomo.json")
        for config in (persona, locomo):
            self.assertEqual(Path(config["run_root"]), project / "outputs")
            self.assertEqual(Path(config["memt_repo"]), REPO_ROOT)
            self.assertTrue(Path(config["data"]["directory"]).is_relative_to(project / "data"))
            self.assertEqual(
                Path(config["trainer"]["argv"][1]), PROJECT / "training/train_native.py"
            )
        self.assertNotEqual(persona["data"]["name"], locomo["data"]["name"])

    def fixture(self, directory):
        config = load_config(PROJECT / "configs/personamem_v2.json")
        config["data"]["directory"] = str(directory)
        for settings in config["data"]["splits"].values():
            settings.update(max_users=None, questions_per_user=None)
        config["data"]["splits"]["validation"]["max_users"] = 1
        config["data"]["splits"]["test"]["max_users"] = 1

        def row(pid, broken=False):
            return dict(
                persona_id=pid,
                user_query="['What should I eat?']",
                correct_answer="fruit",
                incorrect_answers="invalid" if broken else json.dumps(["cake", "candy", "soda"]),
                pref_type="explicit",
                topic_query="food",
                related_conversation_snippet=json.dumps(
                    [{"role": "user", "content": "I like fruit"}]
                ),
                chat_history_32k_link=f"data/chat_history_32k/chat_history_persona{pid}.json",
            )

        data = {
            "train": [row(2, broken=True), row(1), row(2), row(9), row(0)],
            "validation": [row(0), row(1), row(9)],
            "test": [row(3), row(9)],
        }
        paths = {"train": "train.csv", "validation": "val.csv", "test": "benchmark.csv"}
        for split, rows in data.items():
            path = directory / "benchmark/text" / paths[split]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for pid in range(10):
            path = directory / f"data/chat_history_32k/chat_history_persona{pid}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "metadata": {"expanded_persona": "PRIVATE_ANNOTATION"},
                        "chat_history": [
                            {"role": "system", "content": "SYSTEM_ANNOTATION"},
                            {"role": "user", "content": f"user {pid} first"},
                            {"role": "assistant", "content": "second"},
                        ],
                    }
                )
            )
        return config

    def test_relative_inheritance_typed_overrides_and_unknown_key(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base.json").write_text(
                json.dumps({"training": {"steps": 10, "seed": 42}, "users": [1]})
            )
            (root / "child.json").write_text(
                json.dumps({"extends": "base.json", "training": {"steps": 20}})
            )
            config = load_config(root / "child.json", ["training.steps=30", "users=null"])
            self.assertEqual(config, {"training": {"steps": 30, "seed": 42}, "users": None})
            with self.assertRaises(ValueError):
                load_config(root / "child.json", ["training.stpes=30"])
            (root / "base.json").write_text('{"extends":"child.json"}')
            with self.assertRaisesRegex(ValueError, "cycle"):
                load_config(root / "child.json")

    def test_reserve_all_test_users_and_validation_users_before_sampling(self):
        with tempfile.TemporaryDirectory() as folder:
            config = self.fixture(Path(folder))
            benchmark = get_benchmark(config)
            selected, _ = benchmark.user_partition()
            self.assertEqual(selected, {"train": [1, 2], "validation": [0], "test": [3]})
            # User 9 is excluded even though it is outside the sampled test set.
            self.assertEqual(
                [i for rows in benchmark.selected_rows("train").values() for i, _ in rows], [1, 2]
            )
            manifest = benchmark.manifest()
            self.assertEqual(manifest["official_user_overlaps"]["train_test"], [9])
            self.assertEqual(len(manifest["invalid_records"]["train"]), 1)
            self.assertEqual(manifest, benchmark.manifest())
            config["data"]["splits"]["train"]["user_ids"] = [9]
            with self.assertRaises(ValueError):
                get_benchmark(config).user_partition()

    @EVAL_REQUIRED
    def test_history_excludes_annotations_preserves_order_and_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            benchmark = get_benchmark(self.fixture(Path(folder)))
            user = benchmark.evaluation_users()[0]
            self.assertEqual(user.history, "user: user 3 first\n\nassistant: second")
            self.assertNotIn("ANNOTATION", user.history)
            row = deepcopy(benchmark.selected_rows("test")[3][0][1])
            row["chat_history_32k_link"] = "../private.json"
            with self.assertRaises(ValueError):
                benchmark.relative_history(row)

    @EVAL_REQUIRED
    def test_options_use_original_csv_index_prompt_and_public_function(self):
        with tempfile.TemporaryDirectory() as folder:
            benchmark = get_benchmark(self.fixture(Path(folder)))
            index, row = benchmark.selected_rows("train")[2][0]
            self.assertEqual(index, 2)  # Original row 0 was malformed; never renumber.
            state = random.getstate()
            question = benchmark.question("train", index, row)
            self.assertEqual(state, random.getstate())
            from personamem_v2.pm_search import build_options, parse_user_query
            from utils.prompts import PM_ANSWER_PROMPT

            try:
                options, label = build_options(
                    row["correct_answer"], row["incorrect_answers"], index
                )
            finally:
                random.setstate(state)
            self.assertEqual(question.options, options)
            self.assertEqual(question.golden_answer, label)
            self.assertEqual(
                question.prompt,
                PM_ANSWER_PROMPT.format(
                    question=parse_user_query(row["user_query"]), context="", options=options
                ),
            )

    @EVAL_REQUIRED
    def test_official_accuracy_and_pairing_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(
                json.dumps(load_config(PROJECT / "configs/personamem_v2.json"))
            )
            row = dict(
                id="test:4",
                row_idx=4,
                persona_id=3,
                user_id="pm_persona_3",
                question="q",
                model_query="prompt",
                all_options="four options",
                golden_answer="(a)",
                category="explicit",
                status="success",
                response_duration_ms=1,
                search_duration_ms=0,
            )
            for phase, answer in (("before", "<final_answer>(b)"), ("after", "<final_answer>(a)")):
                (root / phase).mkdir()
                (root / phase / "responses.json").write_text(
                    json.dumps({"u": [dict(row, answer=answer)]})
                )
            score(root)
            result = read_json(root / "comparison.json")
            self.assertFalse(result["judge_required"])
            self.assertEqual((result["before"]["accuracy"], result["after"]["accuracy"]), (0, 1))
            self.assertTrue(
                (root / "official-scoring/personamem_v2/after/memt_pm_metrics.xlsx").is_file()
            )
            after = read_json(root / "after/responses.json")
            after["u"][0]["all_options"] = "changed options"
            (root / "after/responses.json").write_text(json.dumps(after))
            with self.assertRaises(RuntimeError):
                paired_responses(root)

    def test_native_sessions_isolate_users_and_restore_each_question(self):
        sessions, requests = [], []

        class Session:
            def __init__(self, client, formatting, parser, state=None):
                self.state, self.messages = state, []
                sessions.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def ingest(self, history):
                self.history = history

            def save_state(self):
                return {"path": self.history + ".snapshot"}

            def chat(self, prompt, **kwargs):
                requests.append((self.state, prompt))
                return dict(answer="(a)", generation_completed=True, output_ids=[1])

        users = [
            UserHistory(
                key,
                key + " history",
                [
                    Question(
                        f"{key}:{n}", "question", f"{key} prompt {n}", "PRIVATE_GOLD", "explicit"
                    )
                    for n in range(2)
                ],
            )
            for key in ("first", "second")
        ]
        native = ModuleType("memt_stack.inference.client")
        native.NativeClient = lambda url: object()
        native.MemTSession = Session
        native.load_chat_format = lambda *a, **k: (
            SimpleNamespace(document=lambda text: list(text)),
            None,
        )
        transformers = ModuleType("transformers")
        transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: object())
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(
                sys.modules, {"memt_stack.inference.client": native, "transformers": transformers}
            ),
            patch(
                "memt_stack.training.evaluation.native_inference.get_benchmark",
                return_value=SimpleNamespace(name="test", evaluation_users=lambda: users),
            ),
        ):
            run(load_config(PROJECT / "configs/personamem_v2.json"), "unused", "local", folder)
            self.assertEqual(len(sessions), 6)
            self.assertEqual(
                [session.state for session in sessions if session.state is None], [None, None]
            )
            self.assertEqual(
                requests,
                [
                    (f"{key} history.snapshot", f"{key} prompt {n}")
                    for key in ("first", "second")
                    for n in range(2)
                ],
            )
            self.assertNotIn("PRIVATE_GOLD", str(requests))


if __name__ == "__main__":
    unittest.main()
