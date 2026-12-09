"""Use an already-installed local Ollama model without changing the scorer."""
import asyncio
import hashlib
import json
import sys
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit


def with_request_options(kwargs, options):
    if set(options) - {"reasoning_effort"}:
        raise ValueError("Only Ollama thinking control is allowed; scorer messages, model and temperature must remain unchanged")
    result = dict(kwargs)
    for key, value in options.items():
        if key in result and result[key] != value:
            raise ValueError(f"Refusing to override scorer parameter: {key}")
        result[key] = value
    return result


def install_request_options(config):
    """Adapt only the backend generation setting; leave judge prompts/rules intact."""
    import utils.llm_client as factory
    original_factory = factory.create_async_openai_client
    options = config["evaluation"]["ollama_judge"].get("request_options", {})
    with_request_options({}, options)
    def create_client(module):
        client, name = original_factory(module)
        if module == "EVAL":
            original_create = client.chat.completions.create
            async def create(*args, **kwargs):
                return await original_create(*args, **with_request_options(kwargs, options))
            client.chat.completions.create = create
        return client, name
    factory.create_async_openai_client = create_client


def request(config, path, payload=None):
    base = config["evaluation"]["ollama_judge"]["base_url"].rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.username or parsed.password:
        raise ValueError("This Ollama provider only accepts a local loopback endpoint")
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as response:
        return json.load(response)


def fingerprint(config):
    options = config["evaluation"]
    models = request(config, "/api/tags")["models"]
    model = next((item for item in models if options["judge_model"] in (item.get("name"), item.get("model"))), None)
    if model is None:
        raise ValueError(f"Ollama model is not installed: {options['judge_model']}; no automatic pull is performed")
    show = request(config, "/api/show", {"model": options["judge_model"]})
    if "completion" not in show.get("capabilities", []):
        raise ValueError("The selected Ollama model cannot generate judge answers")
    return {"provider": "ollama", "model": options["judge_model"], "model_digest": model["digest"],
            "model_size_bytes": model["size"], "details": model.get("details", {}),
            "ollama_version": request(config, "/api/version")["version"],
            "show_sha256": hashlib.sha256(json.dumps(show, sort_keys=True).encode()).hexdigest(),
            "parameters": show.get("parameters"), "thinking_metadata": show.get("thinking", "model_default"),
            "request_options": options["ollama_judge"].get("request_options", {})}


def prepare(config):
    options = config["evaluation"]
    metadata = fingerprint(config)
    base_url = options["ollama_judge"]["base_url"].rstrip("/") + "/v1"
    content = (f"EVAL_MODEL={options['judge_model']}\nEVAL_BASE_URL={base_url}\n"
               "EVAL_API_KEY=ollama\nEVAL_MAX_RETRIES=0\nEVAL_TIMEOUT_SECONDS=300\n")
    path = Path(options["judge_env_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != content:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(content)
        temporary.chmod(0o600)
        temporary.replace(path)
    return dict(metadata, base_url=base_url, external_api_required=False,
                paper_judge_model="gpt-4.1-mini", same_as_paper_judge=False,
                service_lifecycle="Existing shared Ollama service; not restarted, stopped, pulled or unloaded",
                request_temperature=0)


async def controls(config, base_url, request_options=None):
    from openai import AsyncOpenAI
    repo = Path(config["eval_repo"])
    sys.path.insert(0, str(repo / "scripts"))
    sys.path.insert(0, str(repo / "scripts/locomo"))
    from locomo_eval import locomo_grader
    options = config["evaluation"]
    client = AsyncOpenAI(base_url=base_url, api_key="ollama", timeout=300, max_retries=0)
    cases = [("What is two plus two?", "4", "4", True),
             ("Which city does Alice live in?", "Beijing", "Shanghai", False),
             ("When was the meeting?", "7 May 2023", "May 7th, 2023", True),
             ("Which city does Alice live in?", "Beijing", "I do not know.", False)]
    rows = []
    try:
        for question, gold, answer, expected in cases:
            raw = {}
            async def create(**kwargs):
                if request_options:
                    kwargs = with_request_options(kwargs, request_options)
                response = await client.chat.completions.create(**kwargs)
                raw.update(text=response.choices[0].message.content, finish_reason=response.choices[0].finish_reason)
                return response
            proxy = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            actual = await locomo_grader(proxy, options["judge_model"], question, gold, answer, asyncio.Semaphore(1))
            rows.append({"question": question, "gold": gold, "answer": answer, "expected": expected,
                         "actual": actual, "matched": actual == expected, **raw})
    finally:
        await client.close()
    return {"scope": "Basic integration controls, not a benchmark score or proof of judge quality",
            "passed": all(row["matched"] for row in rows), "correct_controls": sum(row["matched"] for row in rows), "total": len(rows), "cases": rows}


@contextmanager
def running(config, output):
    from memt_stack.training.artifacts import dump
    metadata = prepare(config)
    qualification = asyncio.run(controls(config, base_url=metadata["base_url"],
                                        request_options=config["evaluation"]["ollama_judge"].get("request_options", {})))
    metadata.update(basic_controls_passed=qualification["passed"],
                    basic_controls_correct=qualification["correct_controls"], basic_controls_total=qualification["total"])
    output = Path(output)
    dump(output / "local-judge-controls.json", qualification)
    dump(output / "judge-provenance.json", metadata)
    yield metadata
