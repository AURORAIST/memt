"""Guard the workflow's failure/resume and native-input boundaries."""

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from memt_stack.training.benchmarks.locomo import conversation_text
from memt_stack.training.config import load_config
from memt_stack.training.pipeline.flow import (
    Blocked,
    Flow,
    generation_settings,
    native_checkpoint,
    publish_judge_result,
    read_json,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PROJECT = REPO_ROOT / "memt"
TRAINING = REPO_ROOT / "src/memt_stack/training"
EVAL_REPO = Path(load_config(PROJECT / "configs/personamem_v2.json")["eval_repo"])
EVAL_REQUIRED = unittest.skipUnless(
    EVAL_REPO.is_dir(), "requires the external OmniMemEval scoring repo"
)


def _normalize(text):
    """Map pre-consolidation package names so logic comparisons stay meaningful."""
    return (
        text.replace("memt_sglang", "memt_stack.inference")
        .replace("memt_training", "memt_stack.training")
        .replace("gmmr_store", "memt_stack.snapshot_store")
        .replace("memt_stack.gmmr", "memt_stack.matrix_memory")
        .replace("memt_stack.store", "memt_stack.snapshot_store")
    )


class WorkflowTests(unittest.TestCase):
    def test_published_hf_memory_source_is_pinned_and_unchanged(self):
        root = TRAINING / "vendor/memt_nano_hf"
        metadata = read_json(root / "source.json")
        self.assertEqual(metadata["revision"], "4c08f5aa0a07972ea9c5525fafdcd2af05a326d0")
        for name, digest in metadata["files_sha256"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)

    def test_dense_adapter_inherits_released_memory_and_inference_paths(self):
        repo = Path(load_config(PROJECT / "configs/personamem_v2.json")["memt_repo"])
        tree = ast.parse((repo / "src/memt_stack/inference/models/qwen35/model.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        self.assertEqual([base.id for base in cls.bases], ["MemTQwen3_5MoeForCausalLM"])
        self.assertEqual(
            {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}, {"__init__"}
        )
        for name in ("model.py", "integration.py", "weights.py"):
            relative = "src/memt_stack/inference/models/qwen/" + name
            head = relative
            original = subprocess.check_output(
                ["git", "-C", str(repo), "show", "HEAD:" + head], text=True
            )
            self.assertEqual(
                ast.dump(ast.parse(_normalize(original))),
                ast.dump(ast.parse(_normalize((repo / relative).read_text()))),
            )

    def make_flow(self, folder):
        return Flow(load_config(PROJECT / "configs/personamem_v2.json"), run_root=folder)

    def test_changing_only_judge_does_not_change_generation_settings(self):
        before = load_config(PROJECT / "configs/personamem_v2.json")
        after = json.loads(json.dumps(before))
        after["evaluation"].update(
            judge_provider="external", judge_model="gpt-4.1-mini", judge_env_file="different.env"
        )
        self.assertEqual(
            generation_settings(before, "/tmp/run"), generation_settings(after, "/tmp/run")
        )
        after["training"]["steps"] += 1
        self.assertNotEqual(
            generation_settings(before, "/tmp/run"), generation_settings(after, "/tmp/run")
        )

    def test_failed_judge_controls_do_not_become_accepted_accuracy(self):
        report = {"accuracy_before": 0.9, "accuracy_after": 0.9}
        comparison = {
            "judge": {"basic_controls_passed": False},
            "before": {"accuracy": 0.0},
            "after": {"accuracy": 0.0},
        }
        publish_judge_result(report, comparison)
        self.assertIsNone(report["accuracy_before"])
        self.assertIsNone(report["accuracy_after"])
        self.assertEqual(report["raw_judge_scores"], {"before": 0.0, "after": 0.0})
        self.assertFalse(report["judge_qualified"])

    def test_ollama_options_cannot_change_public_scorer_messages(self):
        from memt_stack.training.evaluation.judge import with_request_options

        original = {
            "messages": [{"role": "user", "content": "unchanged prompt"}],
            "temperature": 0,
            "model": "qwen3.5:9b",
        }
        adapted = with_request_options(original, {"reasoning_effort": "none"})
        self.assertEqual(adapted["messages"], original["messages"])
        self.assertEqual(adapted["temperature"], 0)
        self.assertNotIn("reasoning_effort", original)
        with self.assertRaises(ValueError):
            with_request_options(original, {"messages": []})

    def test_rejects_unadapted_qwen_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
            with self.assertRaises(Blocked):
                native_checkpoint(path)

    def test_original_transport_and_session_logic_are_unchanged(self):
        config = load_config(PROJECT / "configs/personamem_v2.json")
        repo = Path(config["memt_repo"])
        for name in ("native.py", "session.py"):
            relative = "src/memt_stack/inference/client/" + name
            head = relative
            original = subprocess.check_output(
                ["git", "-C", str(repo), "show", "HEAD:" + head], text=True
            )
            current = (repo / relative).read_text()
            self.assertEqual(
                ast.dump(ast.parse(_normalize(original))),
                ast.dump(ast.parse(_normalize(current))),
            )

    def test_released_memory_math_is_unchanged(self):
        repo = Path(load_config(PROJECT / "configs/personamem_v2.json")["memt_repo"])
        relative = "src/memt_stack/inference/models/qwen/layer.py"
        head = relative
        original = ast.parse(
            _normalize(
                subprocess.check_output(["git", "-C", str(repo), "show", "HEAD:" + head], text=True)
            )
        )
        current = ast.parse(_normalize((repo / relative).read_text()))

        def methods(tree, class_name, names):
            cls = next(
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == class_name
            )
            return {
                node.name: ast.dump(node)
                for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name in names
            }

        # The working tree already includes another family's optional gate_rank
        # extension. Preserve it; this profile has gate_rank == head_dim and
        # its actual update/normalization equations must match the release.
        for cls, names in (
            ("QwenMemoryBlock", {"_log_decay", "_write_gates", "_symmetric_inputs"}),
            ("MemTRMSNormGated", {"forward"}),
        ):
            self.assertEqual(methods(original, cls, names), methods(current, cls, names))
        relative = "src/memt_stack/inference/models/qwen/ops/packed.py"
        head = relative
        original = subprocess.check_output(
            ["git", "-C", str(repo), "show", "HEAD:" + head], text=True
        )
        self.assertEqual(
            ast.dump(ast.parse(_normalize(original))),
            ast.dump(ast.parse(_normalize((repo / relative).read_text()))),
        )

    def test_paired_scoring_rejects_different_gold_inputs(self):
        from memt_stack.training.evaluation.score_locomo import paired_responses

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for phase, gold in (("before", "one"), ("after", "two")):
                (root / phase).mkdir()
                (root / phase / "responses.json").write_text(
                    json.dumps({"group": [{"question": "q", "golden_answer": gold, "category": 4}]})
                )
            with self.assertRaises(RuntimeError):
                paired_responses(root)

    @EVAL_REQUIRED
    def test_blocked_step_is_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            flow = self.make_flow(directory)

            def unavailable():
                raise Blocked("missing judge configuration")

            with self.assertRaises(Blocked):
                flow.stage("score", unavailable)
            report = read_json(flow.path)
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(report["stages"]["score"]["status"], "blocked")
            self.assertIsNone(report["accuracy_after"])

    @EVAL_REQUIRED
    def test_cached_steps_require_unchanged_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            flow = self.make_flow(directory)
            output = Path(directory) / "artifact.txt"
            calls = []

            def work():
                calls.append(1)
                output.write_text(str(len(calls)))
                return {"artifacts": [str(output)]}

            flow.stage("before", work, cache=True, signature="initial")
            flow.stage("before", work, cache=True, signature="initial")
            self.assertEqual(len(calls), 1)
            output.write_text("changed externally")
            flow.stage("before", work, cache=True, signature="initial")
            self.assertEqual(len(calls), 2)
            flow.stage("before", work, cache=True, signature="different checkpoint")
            self.assertEqual(len(calls), 3)

    def test_native_history_uses_chronology_and_excludes_labels(self):
        conversation = {
            "session_10": [{"speaker": "B", "text": "late"}],
            "session_10_date_time": "later",
            "session_2": [{"speaker": "A", "text": "early"}],
            "session_2_date_time": "earlier",
            "qa": [{"answer": "NEVER_SEND_THIS_LABEL"}],
            "event_summary": "NEVER_SEND_THIS_SUMMARY",
        }
        text = conversation_text(conversation)
        self.assertLess(text.index("early"), text.index("late"))
        self.assertNotIn("NEVER_SEND", text)

    @EVAL_REQUIRED
    def test_metric_mapping_calls_published_implementation(self):
        root = Path(load_config(PROJECT / "configs/personamem_v2.json")["eval_repo"])
        sys.path.insert(0, str(root / "scripts"))
        sys.path.insert(0, str(root / "scripts/locomo"))
        from locomo_metric import calculate_scores

        metrics = calculate_scores(
            {
                "group": [
                    {"status": "success", "category": 4, "llm_judgments": {"judgment_1": True}},
                    {"status": "success", "category": 4, "llm_judgments": {"judgment_1": False}},
                ]
            }
        )
        self.assertEqual(metrics["metrics"]["llm_judge_score"], 0.5)


if __name__ == "__main__":
    unittest.main()
