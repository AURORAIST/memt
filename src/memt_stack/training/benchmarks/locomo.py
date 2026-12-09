"""LoCoMo data adaptation; the previously validated formatting is preserved."""
import json
import re
import shutil
import subprocess
from pathlib import Path

from .base import Question, UserHistory, enable_public_modules, file_hash, select_users


def conversation_text(conversation):
    sessions = sorted((key for key in conversation if re.fullmatch(r"session_\d+", key)), key=lambda key: int(key.split("_")[1]))
    chunks = []
    for key in sessions:
        lines = [f"### {key}", f"Date: {conversation.get(key + '_date_time', '')}"]
        for turn in conversation[key]:
            line = f"{turn['speaker']}: {turn['text']}"
            if turn.get("blip_caption"):
                line += f" (description of attached image: {turn['blip_caption']})"
            lines.append(line)
        chunks.append("\n".join(lines))
    if not chunks:
        raise ValueError("Conversation has no sessions")
    return "\n\n".join(chunks)


def training_records(data, indices, tokenizer, query_template, max_tokens):
    result = []
    for index in indices:
        conversation = data[index]["conversation"]
        turns = []
        for key in sorted((k for k in conversation if k.startswith("session_") and not k.endswith("date_time")), key=lambda k: int(k.split("_")[1])):
            for turn in conversation[key]:
                line = f"Date: {conversation.get(key + '_date_time', '')}\n{turn['speaker']}: {turn['text']}"
                if turn.get("blip_caption"):
                    line += f" (description of attached image: {turn['blip_caption']})"
                turns.append((turn.get("dia_id"), line))
        for number, qa in enumerate(data[index]["qa"]):
            if qa.get("category") == 5 or not qa.get("answer"):
                continue
            evidence = set(qa.get("evidence", []))
            selected = [line for identifier, line in turns if identifier in evidence]
            if not selected:
                continue
            history = "\n".join(selected)
            if len(tokenizer.encode(history)) > max_tokens:
                continue  # No silent truncation of the supporting evidence.
            result.append({"id": f"conversation-{index}-qa-{number}", "history": history,
                           "question": query_template.format(question=qa["question"]), "answer": str(qa["answer"]),
                           "conversation_index": index})
    return result


class LoCoMo:
    name = "locomo"
    requires_judge = True
    scoring_script = "score_locomo.py"
    public_sources = ("scripts/locomo/locomo_eval.py", "scripts/locomo/locomo_metric.py", "scripts/locomo/locomo_common.py", "scripts/utils/prompts.py", "scripts/utils/nlp_metrics.py")

    def __init__(self, config):
        self.config = config
        self.root = Path(config.get("data", {}).get("directory", Path(config["eval_repo"]) / "data/locomo"))
        self.path = self.root / "locomo10.json"

    def split_ids(self):
        c = self.config
        splits = c.get("data", {}).get("splits", {})
        ids = {"train": splits.get("train", {}).get("user_ids", c["training"].get("train_conversations", [])),
               "validation": splits.get("validation", {}).get("user_ids", c["training"].get("validation_conversations", [])),
               "test": splits.get("test", {}).get("user_ids", c["evaluation"].get("conversation_indices", []))}
        for name, values in ids.items():
            if not values or len(values) != len(set(values)) or any(type(v) is not int or not 0 <= v < 10 for v in values):
                raise ValueError(f"Invalid LoCoMo conversation indices for {name}")
            ids[name] = select_users(values, dict(splits.get(name, {}), user_ids=values))
        if any(set(ids[a]) & set(ids[b]) for a, b in (("train","validation"),("train","test"),("validation","test"))):
            raise ValueError("Training, validation and test conversations must be disjoint")
        return ids

    def prepare(self):
        if not self.path.is_file():
            original = Path(self.config["eval_repo"]) / "data/locomo"
            subprocess.run([self.config["python"], str(original / "prepare_locomo.py")], check=True)
            if original / "locomo10.json" != self.path:
                self.root.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original / "locomo10.json", self.path)
        return self.manifest()

    def manifest(self):
        rows = json.loads(self.path.read_text())
        if len(rows) != 10:
            raise ValueError("Expected the published ten LoCoMo conversations")
        ids = self.split_ids()
        return {"dataset": self.name, "source": "snap-research/locomo via published preparation script",
                "files": {str(self.path): file_hash(self.path)}, "official_users": {"all": len(rows)},
                "selected_users": ids, "scope": self.config["evaluation"]["scope"]}

    def evaluation_users(self):
        enable_public_modules(self.config)
        from locomo.locomo_common import filter_eval_qas, group_id_for
        rows = json.loads(self.path.read_text())
        settings = self.config.get("data", {}).get("splits", {}).get("test", {})
        limit = settings.get("questions_per_user", self.config["evaluation"].get("max_questions_per_conversation"))
        result = []
        for index in self.split_ids()["test"]:
            record = rows[index]
            qas = filter_eval_qas(record["qa"])
            if limit is not None:
                qas = qas[:limit]
            questions = [Question(f"conversation-{index}-qa-{n}", qa["question"],
                         self.config["evaluation"]["query_template"].format(question=qa["question"]),
                         str(qa["answer"]), qa["category"]) for n, qa in enumerate(qas)]
            if not questions:
                raise ValueError("No evaluation questions selected")
            result.append(UserHistory(group_id_for(index), conversation_text(record["conversation"]), questions,
                                      {"conversation_index": index}))
        return result

    def training_records(self, split, tokenizer, max_tokens):
        rows = training_records(json.loads(self.path.read_text()), self.split_ids()[split], tokenizer,
                                self.config["evaluation"]["query_template"], max_tokens)
        limit = self.config.get("data", {}).get("splits", {}).get(split, {}).get("questions_per_user")
        if limit is None:
            return rows
        if type(limit) is not int or limit < 1:
            raise ValueError("questions_per_user must be positive or null")
        counts, selected = {}, []
        for row in rows:
            index = row["conversation_index"]
            counts[index] = counts.get(index, 0) + 1
            if counts[index] <= limit:
                selected.append(row)
        return selected
