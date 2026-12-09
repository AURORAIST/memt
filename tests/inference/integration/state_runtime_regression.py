"""Record/compare a live server's state lifecycle, query scores and FP32 snapshots.

Run against an isolated local server with at least four session slots and the
same checkpoint/configuration before and after a runtime change. --compare
requires exact equality of tensor hashes, generated tokens and output scores.
--state-directory is the server's local snapshot directory. No server is started
or stopped by this tool; existing sessions are never modified.
"""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from safetensors.torch import load_file
from transformers import AutoTokenizer

from memt_stack.inference.client import MemTSession, NativeClient, load_chat_format


def run(url, checkpoint, state_directory, *, session_prefix=None):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    formatting, parser = load_chat_format(
        checkpoint,
        tokenizer=tokenizer,
        chat_template_kwargs={"enable_thinking": False},
    )
    client = NativeClient(url)
    prefix = session_prefix or "runtime-regression-" + uuid4().hex[:12]
    created = []
    observations = {"queries": {}, "snapshots": {}}

    def scored_transport(payload):
        if "|query|" in payload["rid"]:
            payload = dict(payload, return_logprob=True)
        return client._http("/generate", payload)

    client.transport = scored_transport

    def create(name, **options):
        session = client.create_session(prefix + name, **options)
        created.append(session)
        return session

    def snapshot(name, session, lease, transaction=None):
        options = dict(
            file=f"{prefix}-{name}.safetensors",
            encoding=formatting.encoding,
        )
        if transaction is not None:
            options["transaction"] = transaction
        result = client.control(session, "export", lease=lease, **options)
        tensors = load_file(str(state_directory / result["file"]))
        observations["snapshots"][name] = {
            key: {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
            }
            for key, tensor in tensors.items()
        }
        return result["file"]

    def query(name, session, lease):
        result = client.query(
            session,
            formatting.prompt(
                [{"role": "user", "content": "What is Alice's favorite color?"}]
            ),
            lease=lease,
            max_new_tokens=16,
            sampling={"temperature": 0},
        )
        scores = result["meta_info"]["output_token_logprobs"]
        if not scores:
            raise RuntimeError("Server returned no query token scores")
        observations["queries"][name] = dict(text=result["text"], token_scores=scores)

    try:
        a = create("a")
        with client.lease(a) as lease:
            query("empty", a, lease)
            snapshot("empty", a, lease)
            client.control(a, "begin", lease=lease, transaction="initial")
            for text in (
                "Alice's favorite color is turquoise.",
                "Alice lives in Shanghai and enjoys cycling.",
            ):
                client.commit(
                    a, formatting.document(text), lease=lease, transaction="initial"
                )
            query("before_publish", a, lease)
            snapshot("candidate", a, lease, "initial")
            b = create("b", source=a, source_lease=lease)
            with client.lease(b) as b_lease:
                snapshot("clone_before_publish", b, b_lease)
            client.control(a, "publish", lease=lease, transaction="initial")
            published_file = snapshot("published", a, lease)
            query("published", a, lease)
            client.control(a, "begin", lease=lease, transaction="discard")
            client.commit(
                a,
                formatting.document("Alice's favorite color is orange."),
                lease=lease,
                transaction="discard",
            )
            snapshot("discarded_candidate", a, lease, "discard")
            client.control(a, "abort", lease=lease, transaction="discard")
            snapshot("after_abort", a, lease)
            query("after_abort", a, lease)
            c = create("c", source=a, source_lease=lease)
            with client.lease(c) as c_lease:
                snapshot("clone_published", c, c_lease)
                query("clone_published", c, c_lease)
        with client.lease(b) as lease:
            with client.transaction(b, lease=lease) as txn:
                client.control(
                    b,
                    "import",
                    lease=lease,
                    transaction=txn,
                    file=published_file,
                    encoding=formatting.encoding,
                )
                snapshot("import_candidate", b, lease, txn)
            query("imported", b, lease)
            snapshot("imported", b, lease)
        client.reset(a)
        with client.lease(a) as lease:
            snapshot("reset", a, lease)
            query("reset", a, lease)
        with MemTSession(client, formatting, parser, session=prefix + "ui") as session:
            session.ingest("Alice's favorite color is turquoise.")
            saved = session.save_state()
            session.load_state(saved["path"])
            with client.lease(session.id) as lease:
                snapshot("client_save_load", session.id, lease)
        snapshots, queries = observations["snapshots"], observations["queries"]
        assert (
            snapshots["empty"]
            == snapshots["clone_before_publish"]
            == snapshots["reset"]
            == {}
        )
        assert (
            snapshots["published"]
            == snapshots["candidate"]
            == snapshots["after_abort"]
            == snapshots["clone_published"]
            == snapshots["imported"]
            == snapshots["import_candidate"]
        )
        assert snapshots["discarded_candidate"] != snapshots["published"]
        assert queries["empty"] == queries["before_publish"] == queries["reset"]
        assert (
            queries["published"]
            == queries["after_abort"]
            == queries["clone_published"]
            == queries["imported"]
        )
        return observations
    finally:
        for session in reversed(created):
            client.close(session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--state-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    result = run(args.url, args.checkpoint, args.state_directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.compare and result != json.loads(args.compare.read_text()):
        raise RuntimeError(
            "Runtime regression: snapshots, output tokens or scores differ"
        )
    print(
        f"Passed: {len(result['snapshots'])} snapshots, {len(result['queries'])} scored queries"
    )


if __name__ == "__main__":
    main()
