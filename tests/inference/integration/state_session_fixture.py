"""Client, formatting and exact observations shared by service lifecycle checks."""

import hashlib
from uuid import uuid4

from safetensors.torch import load_file
from transformers import AutoTokenizer

from memt_stack.inference.client import NativeClient, load_chat_format


class ServiceStateFixture:
    def __init__(self, url, checkpoint, state_directory):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.formatting, _ = load_chat_format(
            checkpoint,
            tokenizer=tokenizer,
            chat_template_kwargs={"enable_thinking": False},
        )
        self.client = NativeClient(url)
        self.directory = state_directory
        self.prefix = "state-lifecycle-" + uuid4().hex[:12]
        self.created = []
        self.counter = 0

        def transport(payload):
            if "|query|" in payload["rid"]:
                payload = dict(payload, return_logprob=True)
            return self.client._http("/generate", payload)

        self.client.transport = transport

    def create(self, name):
        session = self.client.create_session(self.prefix + name)
        self.created.append(session)
        return session

    def snapshot(self, session, lease):
        self.counter += 1
        result = self.client.control(
            session,
            "export",
            lease=lease,
            file=f"{self.prefix}-{self.counter}.safetensors",
            encoding=self.formatting.encoding,
        )
        return {
            key: hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
            for key, tensor in load_file(str(self.directory / result["file"])).items()
        }

    def query(self, session, lease, name):
        result = self.client.query(
            session,
            self.formatting.prompt(
                [{"role": "user", "content": f"What is {name}'s favorite color?"}]
            ),
            lease=lease,
            max_new_tokens=8,
            sampling={"temperature": 0},
        )
        scores = result["meta_info"]["output_token_logprobs"]
        if not scores:
            raise RuntimeError("Missing query scores")
        return dict(text=result["text"], token_scores=scores)

    def close(self):
        for session in reversed(self.created):
            self.client.close(session)
        self.created.clear()
