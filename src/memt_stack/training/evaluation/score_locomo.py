"""Call the published OmniMemEval judge and metric function without modification."""
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from memt_stack.training.artifacts import dump, read_json, sha256


def paired_responses(run):
    pair = {phase: read_json(run / phase / "responses.json") for phase in ("before", "after")}
    def inputs(grouped):
        return {group: [(row["question"], row["golden_answer"], row["category"]) for row in rows] for group, rows in grouped.items()}
    if inputs(pair["before"]) != inputs(pair["after"]):
        raise RuntimeError("Training-before/after inputs or reference answers differ")
    return pair


def auxiliary_scores(run, repo, options, calculate_scores, convert_numpy_types):
    from utils.nlp_metrics import calculate_nlp_metrics, init_nlp
    init_nlp()
    summaries = {}
    for phase, grouped in paired_responses(run).items():
        augmented = {}
        for group, rows in grouped.items():
            augmented[group] = []
            for row in rows:
                if row.get("status") != "success":
                    raise RuntimeError("Cannot silently skip failed answers")
                augmented[group].append(dict(row, nlp_metrics=calculate_nlp_metrics(row["golden_answer"], row["answer"], "", ["lexical"])))
        metrics = convert_numpy_types(calculate_scores(augmented))
        # No judgment has run. Never present the aggregator's empty-judge zero
        # as an accuracy. Only the published auxiliary lexical values are used.
        summaries[phase] = {"lexical": metrics["metrics"]["lexical"], "questions": sum(len(rows) for rows in augmented.values())}
    result = {"scope": options["scope"], "primary_judge_accuracy": None,
              "implementation": str(repo / "scripts/utils/nlp_metrics.py"),
              "implementation_sha256": sha256(repo / "scripts/utils/nlp_metrics.py"), **summaries}
    dump(run / "auxiliary-comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--auxiliary-only", action="store_true", help="Compute published lexical metrics, leaving judge accuracy explicitly unavailable")
    args = parser.parse_args()
    args.run = args.run.resolve()
    config = read_json(args.run / "config.json")
    repo = Path(config["eval_repo"])
    sys.path.insert(0, str(repo / "scripts"))
    sys.path.insert(0, str(repo / "scripts/locomo"))
    import locomo_eval
    from locomo_metric import calculate_scores, convert_numpy_types
    if args.auxiliary_only:
        auxiliary_scores(args.run, repo, config["evaluation"], calculate_scores, convert_numpy_types)
        return
    paired_responses(args.run)
    os.environ["OMNIMEMEVAL_ENV_FILE"] = config["evaluation"]["judge_env_file"]
    options = config["evaluation"]
    judge = read_json(args.run / "judge-provenance.json")
    from memt_stack.training.evaluation.judge import install_request_options
    install_request_options(config)
    scoring_identity = hashlib.sha256((sha256(options["judge_env_file"]) + sha256(repo / "scripts/locomo/locomo_eval.py") + sha256(__file__) + json.dumps(judge, sort_keys=True)).encode()).hexdigest()[:16]
    working = args.run / "official-scoring" / scoring_identity
    working.mkdir(parents=True, exist_ok=True)
    os.chdir(working)
    summaries = {}
    for phase in ("before", "after"):
        source = args.run / phase / "responses.json"
        expected = read_json(source)
        count = sum(len(rows) for rows in expected.values())
        if not count:
            raise RuntimeError("No generated answers to score")
        target = working / "results/locomo" / f"memt-{phase}"
        target.mkdir(parents=True, exist_ok=True)
        saved = target / "input-sha256.txt"
        digest = sha256(source)
        if saved.exists() and saved.read_text().strip() != digest:
            raise RuntimeError("Response input changed; refuse to reuse judge checkpoints from another input")
        saved.write_text(digest + "\n")
        shutil.copyfile(source, target / "memt_locomo_responses.json")
        # `frame` is only a result filename here. There is no MemT retrieval
        # adapter in this release, so we call the original Python entry point
        # with native MemT responses rather than pretending to be another lib.
        asyncio.run(locomo_eval.main("memt", version=phase, nlp_options=options["nlp_options"],
                                   num_runs=options["judge_runs"], llm_workers=options["judge_workers"], skip_failed_judge=False))
        judged = read_json(target / "memt_locomo_judged.json")
        records = [row for group in judged.values() for row in group]
        if len(records) != count or any(row.get("status") != "success" or len(row.get("llm_judgments", {})) != options["judge_runs"] for row in records):
            raise RuntimeError("Official scorer did not produce complete valid judgments")
        metrics = convert_numpy_types(calculate_scores(judged))
        dump(target / "official-metrics.json", metrics)
        summaries[phase] = {"accuracy": metrics["metrics"]["llm_judge_score"], "questions": count,
                            "metrics": str(target / "official-metrics.json")}
    # This only presents values computed by the published calculate_scores.
    dump(args.run / "comparison.json", {"scope": options["scope"], "scorer": str(repo / "scripts/locomo/locomo_eval.py"),
         "scorer_sha256": sha256(repo / "scripts/locomo/locomo_eval.py"), "judge_model": options["judge_model"], "judge": judge, **summaries,
         "improvement_percentage_points": 100 * (summaries["after"]["accuracy"] - summaries["before"]["accuracy"])})


if __name__ == "__main__":
    main()
