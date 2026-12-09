# ruff: noqa: E402
"""Disclosed small-model training adaptation, using native client tokenization.

Frozen pretrained Qwen + released MemT memory; supervised CE is a minimal
single-GPU recipe, not the authors' unavailable two-stage training implementation.
LoCoMo conversations are split before constructing any training records.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors.torch import load_file

from memt_stack.inference.client import load_chat_format
from memt_stack.training.artifacts import dump, read_json
from memt_stack.training.benchmarks import get_benchmark
from memt_stack.training.models.memory import MemoryModel, backbone_digest, read_memory
from memt_stack.training.train.export import export


def training_model(checkpoint, seed=42, base=None):
    if read_json(Path(checkpoint) / "config.json")["model_type"] == "memt_qwen3_5_dense":
        from memt_stack.training.models.qwen35 import Qwen35TrainingModel
        return Qwen35TrainingModel(checkpoint, seed=seed, base=base)
    return NativeTrainingModel(checkpoint, seed=seed, base=base)


class NativeTrainingModel(MemoryModel):
    def __init__(self, checkpoint, seed=42, base=None):
        super().__init__(seed=seed, base=base)
        self.chat_format, _ = load_chat_format(checkpoint, tokenizer=self.tokenizer, chat_template_kwargs={"enable_thinking": False})
        weights = load_file(Path(checkpoint) / "memory.safetensors")
        self.load_memory({name.removeprefix("model.layers.").replace(".self_attn.memt.", ".", 1): value for name, value in weights.items()})

    def capture(self, index):
        def hook(module, args):
            hidden = args[0]
            if self.phase == "commit":
                self.hidden[index] = hidden
            if self.phase in ("commit", "read"):
                self.pending[index] = read_memory(self.blocks[index], hidden, self.states[index])
        return hook

    def prompt(self, content, answer=None):
        messages = [{"role": "user", "content": content}]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return self.chat_format.render(messages, generation=answer is None, thinking=False)

    def encode_histories(self, histories, variant="normal"):
        if len(histories) != 1:
            raise ValueError("The first native-aligned training recipe uses batch size 1")
        ids = torch.tensor([self.chat_format.document(histories[0])], device="cuda")
        states = {index: torch.zeros((1, block.num_heads, block.head_dim, block.head_dim), device="cuda") for index, block in self.blocks.items()}
        self.phase = "commit"
        try:
            # Native commit reads the candidate snapshot at the START of each
            # chunk, then writes the chunk's final state into that candidate.
            # Backpropagate through memory reads and the frozen backbone after
            # an injected residual; freezing weights does not detach activations.
            for offset in range(0, ids.shape[1], self.memory_config.chunk_tokens):
                chunk = ids[:, offset:offset + self.memory_config.chunk_tokens]
                self.states, self.hidden = states, {}
                self.backbone.model(input_ids=chunk, use_cache=False)
                states = {index: self.write(block, self.hidden[index], torch.ones_like(chunk), variant, initial=states[index])
                          for index, block in self.blocks.items()}
        finally:
            self.hidden, self.states, self.pending, self.phase = {}, {}, {}, "off"
        return states


# Retained as a compatibility import for earlier LoCoMo experiments.
from memt_stack.training.benchmarks.locomo import training_records  # noqa: F401


@torch.no_grad()
def mean_ce(model, rows):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return sum(float(model.loss([row])) for row in rows) / len(rows)


def train(config, run_directory):
    torch.set_num_threads(4)
    settings = config["training"]
    torch.manual_seed(settings["seed"])
    rng = random.Random(settings["seed"])
    output = Path(run_directory) / "training"
    output.mkdir(exist_ok=True)
    benchmark = get_benchmark(config)
    source_manifest = benchmark.manifest()
    model = training_model(config["initial_checkpoint"], settings["seed"], base=config["adaptation"]["base_checkpoint"])
    query_skipped = {}
    def make(split):
        rows = benchmark.training_records(split, model.tokenizer, settings["history_max_tokens"])
        limit = settings.get("query_max_tokens")
        accepted = [row for row in rows if limit is None or len(model.tokenizer.encode(
            model.prompt(row["question"], row["answer"]), add_special_tokens=False)) <= limit]
        query_skipped[split] = len(rows) - len(accepted)
        return accepted
    training, validation = make("train"), make("validation")
    rng.shuffle(training)
    training = training[:settings["max_training_records"]]
    validation = validation[:settings["validation_records"]]
    if not training or not validation:
        raise ValueError("No usable public training/validation records")
    for row in training + validation:
        prefix = model.tokenizer.encode(model.prompt(row["question"]), add_special_tokens=False)
        complete = model.tokenizer.encode(model.prompt(row["question"], row["answer"]), add_special_tokens=False)
        if complete[:len(prefix)] != prefix or len(complete) <= len(prefix):
            raise RuntimeError(f"Answer supervision is not aligned with the native query prefix: {row['id']}")
    dump(output / "tokenization-check.json", {"passed": True, "records": len(training) + len(validation), "native_prefix_alignment": True})
    for name, records in (("train", training), ("validation", validation)):
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    manifest = {"dataset": benchmark.name, "source_manifest": source_manifest,
                "train_records": len(training), "validation_records": len(validation),
                "used_users": {name: sorted({row.get("user_id", row.get("conversation_index")) for row in rows})
                               for name, rows in (("train", training), ("validation", validation))},
                "data_filtering": getattr(benchmark, "training_audit", {}), "query_budget_skipped": query_skipped,
                "recipe": "CE on evidence-selected training windows; gold evidence used only to prepare training/validation, never test input",
                "native_document_and_query_template": True, "attention_reset_per_chunk": True,
                "chunk_tokens": model.memory_config.chunk_tokens,
                "reads_candidate_state_at_each_chunk_start": True,
                "official_training_implementation": False}
    dump(output / "data-manifest.json", manifest)
    before_hash = backbone_digest(model)
    fixed = training[:16]
    before_loss = mean_ce(model, fixed)
    initial_validation_ce = mean_ce(model, validation)
    dump(output / "initial-metrics.json", {"fixed_training_ce": before_loss, "validation_ce": initial_validation_ce})
    print(json.dumps({"initial_fixed_training_ce": before_loss, "initial_validation_ce": initial_validation_ce}), flush=True)
    parameters = model.memory_parameters()
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"], weight_decay=0.0)
    best_loss, best_step, best_memory = initial_validation_ce, 0, model.memory_state_dict()
    gradients = {}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (output / "training.jsonl").open("w") as log:
        for step in range(1, settings["steps"] + 1):
            row = training[(step - 1) % len(training)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.loss([row])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradients")
            if step == 1:
                gradients = {f"{i}.{name}": None if p.grad is None else float(p.grad.norm()) for i, block in model.blocks.items() for name, p in block.named_parameters()}
                if any(value is None for value in gradients.values()):
                    raise RuntimeError("A memory parameter has no gradient")
            optimizer.step()
            record = {"step": step, "loss": float(loss.detach()), "gradient_norm": float(norm), "seconds": time.perf_counter() - started}
            if step % settings["validate_every"] == 0 or step == settings["steps"]:
                validation_loss = mean_ce(model, validation)
                record["validation_ce"] = validation_loss
                record["fixed_training_ce"] = mean_ce(model, fixed)
                if validation_loss < best_loss:
                    best_loss, best_step, best_memory = validation_loss, step, model.memory_state_dict()
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 10 == 0 or "validation_ce" in record:
                print(json.dumps(record), flush=True)
    if backbone_digest(model) != before_hash:
        raise RuntimeError("Frozen backbone changed")
    model.load_memory(best_memory)
    after_loss = mean_ce(model, fixed)
    if best_step == 0:
        raise RuntimeError("Training did not improve validation CE over initialization")
    if not after_loss < before_loss:
        raise RuntimeError("Training did not decrease fixed-sample CE; refuse to publish a trained checkpoint")
    export(config["adaptation"]["base_checkpoint"], best_memory, config["trained_checkpoint"])
    report = {"official_training_implementation": False, "adaptation": manifest["recipe"], "steps": settings["steps"],
              "selected_step": best_step, "validation_ce_before": initial_validation_ce,
              "validation_ce": best_loss, "fixed_training_ce_before": before_loss,
              "fixed_training_ce_after": after_loss, "backbone_sha256_before_and_after": before_hash,
              "trainable_parameters": sum(p.numel() for p in parameters), "first_step_gradients": gradients,
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3, "data_manifest": manifest,
              "checkpoint": config["trained_checkpoint"]}
    dump(output / "training-report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    train(read_json(args.config), args.run_directory)


if __name__ == "__main__":
    raise SystemExit(main())
