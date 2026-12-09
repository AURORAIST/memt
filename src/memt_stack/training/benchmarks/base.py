"""Small shared data contract; no model code or scoring equations."""
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Question:
    key: str
    question: str
    prompt: str
    golden_answer: str
    category: str | int
    options: str = ""
    topic: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class UserHistory:
    key: str
    history: str
    questions: list[Question]
    metadata: dict = field(default_factory=dict)


def enable_public_modules(config):
    path = str(Path(config["eval_repo"]) / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render_messages(messages):
    """Preserve supplied order and message text; exclude system/annotation data."""
    if not isinstance(messages, list):
        raise ValueError("Expected an ordered list of dialogue messages")
    lines = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "system"}:
            raise ValueError("Invalid dialogue message")
        if message["role"] == "system":
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("The text benchmark requires string message content")
        if content.strip():
            lines.append(f"{message['role']}: {content}")
    if not lines:
        raise ValueError("Dialogue contains no usable messages")
    return "\n\n".join(lines)


def select_users(available, settings):
    available = sorted(set(available))
    chosen = settings.get("user_ids")
    if chosen is None:
        chosen = available
    elif len(chosen) != len(set(chosen)) or not set(chosen).issubset(available):
        raise ValueError("Selected user_ids must be unique and belong to their official split")
    maximum = settings.get("max_users")
    if maximum is not None:
        if type(maximum) is not int or maximum < 1:
            raise ValueError("max_users must be positive or null")
        chosen = chosen[:maximum]
    if not chosen:
        raise ValueError("The selected split contains no users")
    return chosen
