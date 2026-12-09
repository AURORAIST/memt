"""PersonaMem-v2 data adapter; official options and prompts are reused verbatim."""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .base import (
    Question,
    UserHistory,
    enable_public_modules,
    file_hash,
    render_messages,
    select_users,
)


class PersonaMem:
    name = "personamem_v2"
    requires_judge = False
    scoring_script = "score_personamem.py"
    public_sources = ("scripts/personamem_v2/pm_search.py", "scripts/personamem_v2/pm_responses.py",
                      "scripts/personamem_v2/pm_metric.py", "scripts/personamem_v2/pm_common.py",
                      "scripts/personamem_v2/pm_ingestion.py", "scripts/utils/prompts.py")
    csv_files = {"train": "benchmark/text/train.csv", "validation": "benchmark/text/val.csv",
                 "test": "benchmark/text/benchmark.csv"}

    def __init__(self, config):
        self.config = config
        self.options = config["data"]
        self.root = Path(self.options["directory"])
        self.variant = self.options["history_variant"]
        if self.variant not in {"32k", "128k"}:
            raise ValueError("history_variant must be 32k or 128k")
        if not re.fullmatch(r"[0-9a-f]{40}", self.options["revision"]):
            raise ValueError("Pin PersonaMem data.revision to a full dataset commit SHA")
        self._tables = None
        self.invalid_records = {}
        self.training_audit = {}

    def tables(self):
        if self._tables is None:
            tables, invalid = {}, {}
            required = {"persona_id", "user_query", "correct_answer", "incorrect_answers", "pref_type",
                        "topic_query", "related_conversation_snippet", f"chat_history_{self.variant}_link"}
            for split, relative in self.csv_files.items():
                with (self.root / relative).open(newline="", encoding="utf-8-sig") as stream:
                    reader = csv.DictReader(stream)
                    if required - set(reader.fieldnames or []):
                        raise ValueError(f"PersonaMem CSV schema mismatch: {relative}")
                    tables[split] = [(i, row) for i, row in enumerate(reader)]
                if not tables[split]:
                    raise ValueError(f"Empty official split: {split}")
                invalid[split] = {}
                for index, row in tables[split]:
                    try:
                        alternatives = json.loads(row["incorrect_answers"])
                        if not isinstance(alternatives, list) or len(alternatives) != 3 or any(not isinstance(a, str) or not a.strip() for a in alternatives):
                            raise ValueError("Expected exactly three nonempty incorrect answer choices")
                    except (ValueError, TypeError) as exc:
                        invalid[split][index] = {"row_idx": index, "persona_id": int(row["persona_id"]), "reason": str(exc)}
            if self.options["invalid_record_policy"] not in {"exclude", "error"}:
                raise ValueError("invalid_record_policy must be exclude or error")
            if self.options["invalid_record_policy"] == "error" and any(invalid.values()):
                raise ValueError(f"Malformed source multiple-choice rows: {invalid}")
            self._tables, self.invalid_records = tables, invalid
        return self._tables

    def eligible_rows(self, split):
        types = self.options.get("preference_types")
        if types is not None and (not isinstance(types, list) or not types or not all(isinstance(t, str) for t in types)):
            raise ValueError("preference_types must be a nonempty string list or null")
        return [(i, row) for i, row in self.tables()[split] if i not in self.invalid_records[split]
                and (types is None or row["pref_type"] in types)]

    def user_partition(self):
        tables = self.tables()
        ids = {split: {int(row["persona_id"]) for _, row in rows} for split, rows in tables.items()}
        eligible = {split: {int(row["persona_id"]) for _, row in self.eligible_rows(split)} for split in tables}
        if self.options["split_policy"] != "user_disjoint_subset":
            raise ValueError("Use the explicit user_disjoint_subset split policy")
        # Upstream train/val share users, despite the data-card description.
        # Preserve all original rows on disk and apply a recorded subset policy.
        test = select_users(eligible["test"], self.options["splits"]["test"])
        validation = select_users(eligible["validation"] - ids["test"], self.options["splits"]["validation"])
        train = select_users(eligible["train"] - ids["test"] - set(validation), self.options["splits"]["train"])
        return {"train": train, "validation": validation, "test": test}, ids

    def relative_history(self, row):
        relative = row[f"chat_history_{self.variant}_link"]
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not relative.startswith(f"data/chat_history_{self.variant}/"):
            raise ValueError(f"Invalid PersonaMem history path: {relative}")
        if not path.name.endswith(f"_persona{int(row['persona_id'])}.json"):
            raise ValueError("History file does not belong to its persona_id")
        return relative

    def selected_rows(self, split):
        rows = self.eligible_rows(split)
        settings = self.options["splits"][split]
        partition, _ = self.user_partition()
        chosen = partition[split]
        limit = settings["questions_per_user"]
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("questions_per_user must be positive or null")
        grouped = defaultdict(list)
        for index, row in rows:
            pid = int(row["persona_id"])
            if pid in chosen and (limit is None or len(grouped[pid]) < limit):
                grouped[pid].append((index, row))
        if any(not grouped[pid] for pid in chosen):
            raise ValueError("A selected persona has no questions after preference_types filtering")
        return {pid: grouped[pid] for pid in chosen}

    def prepare(self):
        from huggingface_hub import snapshot_download
        self.root.mkdir(parents=True, exist_ok=True)
        source = self.root / "source.json"
        if source.exists():
            previous = json.loads(source.read_text())
            repo = previous.get("repo_id", self.options["repo_id"])
            if repo != self.options["repo_id"] or previous["revision"] != self.options["revision"]:
                raise ValueError("Dataset directory contains another revision; choose a separate data.directory")
        missing = [relative for relative in self.csv_files.values() if not (self.root / relative).is_file()]
        if missing:
            snapshot_download(self.options["repo_id"], repo_type="dataset", revision=self.options["revision"],
                              local_dir=self.root, allow_patterns=missing, max_workers=self.options["download_workers"])
        paths = {self.relative_history(row) for rows in self.tables().values() for _, row in rows}
        if self.options["download_scope"] == "selected":
            paths = {self.relative_history(row) for split in self.csv_files
                     for rows in self.selected_rows(split).values() for _, row in rows}
        elif self.options["download_scope"] != "all":
            raise ValueError("download_scope must be all or selected")
        missing = [relative for relative in sorted(paths) if not (self.root / relative).is_file()]
        if missing:
            snapshot_download(self.options["repo_id"], repo_type="dataset", revision=self.options["revision"],
                              local_dir=self.root, allow_patterns=missing, max_workers=self.options["download_workers"])
        if not source.exists():
            source.write_text(json.dumps({"repo_id": self.options["repo_id"], "revision": self.options["revision"]}, indent=2) + "\n")
        return self.manifest()

    def manifest(self):
        tables = self.tables()
        partition, original_ids = self.user_partition()
        selected = {split: self.selected_rows(split) for split in self.csv_files}
        files = {str(self.root / relative): file_hash(self.root / relative) for relative in self.csv_files.values()}
        for groups in selected.values():
            for rows in groups.values():
                for relative in sorted({self.relative_history(row) for _, row in rows}):
                    path = self.root / relative
                    data = json.loads(path.read_text())
                    render_messages(data["chat_history"])
                    files[str(path)] = file_hash(path)
        return {"dataset": self.name, "source": self.options["repo_id"], "revision": self.options["revision"],
                "history_variant": self.variant, "official_rows": {key: len(value) for key, value in tables.items()},
                "invalid_records": {split: list(rows.values()) for split, rows in self.invalid_records.items()},
                "invalid_record_policy": self.options["invalid_record_policy"],
                "preference_types": self.options.get("preference_types"),
                "official_users": {key: len({int(r['persona_id']) for _, r in value}) for key, value in tables.items()},
                "selected_users": {key: list(value) for key, value in selected.items()},
                "selected_questions": {key: sum(len(rows) for rows in value.values()) for key, value in selected.items()},
                "official_user_overlaps": {f"{a}_{b}": sorted(original_ids[a] & original_ids[b])
                    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))},
                "split_policy": self.options["split_policy"],
                "excluded_from_training": {"benchmark_users": sorted(original_ids["train"] & original_ids["test"]),
                    "reserved_validation_users": partition["validation"]},
                "persona_splits_disjoint": True, "files": files, "scope": self.config["evaluation"]["scope"]}

    def history(self, row):
        data = json.loads((self.root / self.relative_history(row)).read_text())
        return render_messages(data["chat_history"])

    def question(self, split, index, row):
        enable_public_modules(self.config)
        from personamem_v2.pm_search import build_options, parse_user_query
        from utils.prompts import PM_ANSWER_PROMPT
        # The public function deliberately seeds Python's global RNG by row index.
        # Preserve its exact options while keeping that side effect out of training.
        state = random.getstate()
        try:
            options, label = build_options(row["correct_answer"], row["incorrect_answers"], index)
        finally:
            random.setstate(state)
        question = parse_user_query(row["user_query"])
        return Question(f"{split}:{index}", question, PM_ANSWER_PROMPT.format(question=question, context="", options=options),
                        label, row["pref_type"], options, row["topic_query"],
                        {"persona_id": int(row["persona_id"]), "row_idx": index, "split": split})

    def evaluation_users(self):
        result = []
        for pid, rows in self.selected_rows("test").items():
            paths = {self.relative_history(row) for _, row in rows}
            if len(paths) != 1:
                raise ValueError("Questions for one persona reference different history files")
            result.append(UserHistory(f"pm_persona_{pid}", self.history(rows[0][1]),
                                      [self.question("test", i, row) for i, row in rows], {"persona_id": pid}))
        return result

    def training_records(self, split, tokenizer, max_tokens):
        result, skipped = [], Counter()
        strategy = self.config["training"]["history_strategy"]
        if strategy not in {"evidence", "full_history"}:
            raise ValueError("training.history_strategy must be evidence or full_history")
        for pid, rows in self.selected_rows(split).items():
            for index, row in rows:
                history = (render_messages(json.loads(row["related_conversation_snippet"]))
                           if strategy == "evidence" else self.history(row))
                if len(tokenizer.encode(history, add_special_tokens=False)) > max_tokens:
                    skipped["history_exceeds_token_budget"] += 1
                    continue
                q = self.question(split, index, row)
                result.append({"id": q.key, "user_id": pid, "history": history, "question": q.prompt,
                               "answer": "<final_answer>" + q.golden_answer, "split": split})
        self.training_audit[split] = {"accepted": len(result), "skipped": dict(skipped), "strategy": strategy}
        return result
