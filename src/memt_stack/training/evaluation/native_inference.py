"""Run any dataset adapter through the unchanged native MemT session API."""
import argparse
import sys
import time
from pathlib import Path

from memt_stack.training.artifacts import dump, read_json
from memt_stack.training.benchmarks import get_benchmark


def run(config, checkpoint, url, output):
    sys.path.insert(0, str(Path(config["memt_repo"]) / "src"))
    from transformers import AutoTokenizer

    from memt_stack.inference.client import MemTSession, NativeClient, load_chat_format
    benchmark = get_benchmark(config)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    formatting, parser = load_chat_format(checkpoint, tokenizer=tokenizer, chat_template_kwargs={"enable_thinking": False})
    client = NativeClient(url)
    responses = {}
    inference = {"dataset": benchmark.name, "native_client": True, "no_gold_labels_in_requests": True,
                 "scope": config["evaluation"]["scope"], "groups": []}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    snapshots = set()
    for user in benchmark.evaluation_users():
        with MemTSession(client, formatting, parser) as session:
            started = time.perf_counter()
            session.ingest(user.history)
            snapshot = session.save_state()
            ingest_ms = 1000 * (time.perf_counter() - started)
        if snapshot["path"] in snapshots:
            raise RuntimeError("Different users unexpectedly share a snapshot")
        snapshots.add(snapshot["path"])
        responses[user.key] = []
        for question in user.questions:
            with MemTSession(client, formatting, parser, state=snapshot["path"]) as session:
                if session.messages:
                    raise RuntimeError("Restored memory contains an unexpected transcript")
                started = time.perf_counter()
                answer = session.chat(question.prompt, max_new_tokens=config["evaluation"]["max_new_tokens"],
                                      sampling={"temperature": 0}, return_dict=True)
                elapsed = 1000 * (time.perf_counter() - started)
            if not answer["generation_completed"]:
                raise RuntimeError("Answer was truncated; increase evaluation.max_new_tokens")
            # Candidate texts are inputs; their gold designation is never sent.
            responses[user.key].append({"id": question.key, "user_id": user.key,
                "question": question.question, "model_query": question.prompt, "answer": answer["answer"],
                "golden_answer": question.golden_answer, "category": question.category,
                "all_options": question.options, "topic": question.topic, **question.metadata,
                "status": "success", "response_duration_ms": elapsed, "search_duration_ms": 0.0,
                "search_context": "", "output_ids": answer["output_ids"]})
            dump(output / "responses.json", responses)
        inference["groups"].append({"group": user.key, **user.metadata, "snapshot": snapshot["path"],
            "questions": len(user.questions), "history_tokens": len(formatting.document(user.history)), "ingest_ms": ingest_ms})
        dump(output / "inference.json", inference)
        print(f"Completed {user.key}: {len(user.questions)} questions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(read_json(args.config), args.checkpoint, args.url, args.output)


if __name__ == "__main__":
    main()
