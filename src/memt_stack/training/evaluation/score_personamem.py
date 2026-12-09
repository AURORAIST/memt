"""Bridge native answers into the unmodified PersonaMem answer/metric functions."""
import argparse
from pathlib import Path

from memt_stack.training.artifacts import dump, read_json, sha256
from memt_stack.training.benchmarks.base import enable_public_modules


def paired_responses(run):
    pair = {phase: read_json(run / phase / "responses.json") for phase in ("before", "after")}
    keys = ("id", "user_id", "persona_id", "row_idx", "question", "model_query", "all_options", "golden_answer", "category")
    def inputs(grouped):
        return {group: [tuple(row.get(key) for key in keys) for row in rows] for group, rows in grouped.items()}
    if inputs(pair["before"]) != inputs(pair["after"]):
        raise RuntimeError("PersonaMem before/after questions, users, options or labels differ")
    if not pair["before"] or any(not rows for rows in pair["before"].values()):
        raise RuntimeError("No PersonaMem questions to score")
    return pair


def score(run):
    config = read_json(run / "config.json")
    enable_public_modules(config)
    from personamem_v2.pm_metric import calculate_scores
    from personamem_v2.pm_responses import extract_choice_answer
    summaries = {}
    for phase, grouped in paired_responses(run).items():
        official = {}
        for rows in grouped.values():
            for row in rows:
                if row.get("status") != "success":
                    raise RuntimeError("Refusing to omit a failed PersonaMem response")
                key = f"pm_exper_user_{row['row_idx']}_{phase}"
                if key in official:
                    raise RuntimeError("Duplicate public row index in responses")
                correct, normalized = extract_choice_answer(row["answer"], row["golden_answer"])
                official[key] = dict(row, key=key, user_id=key, results=[{
                    "run_id": 1, "answer": normalized, "is_correct": correct,
                    "response_duration_ms": row["response_duration_ms"]}])
        target = run / "official-scoring/personamem_v2" / phase
        target.mkdir(parents=True, exist_ok=True)
        dump(target / "memt_pm_responses.json", official)
        metrics = calculate_scores(official, str(target / "memt_pm_grades.json"), str(target / "memt_pm_metrics.xlsx"))
        count = sum(len(rows) for rows in grouped.values())
        if metrics["metrics"]["total_questions"] != count:
            raise RuntimeError("The public metric omitted PersonaMem questions")
        summaries[phase] = {"accuracy": metrics["metrics"]["accuracy"], "questions": count,
                            "users": len(grouped), "metrics": str(target / "memt_pm_grades.json")}
    repo = Path(config["eval_repo"])
    dump(run / "comparison.json", {"dataset": "personamem_v2", "scope": config["evaluation"]["scope"],
         "judge_required": False, "judge": {"provider": "not_required"},
         "scoring": "Published option construction, answer extraction and multiple-choice accuracy",
         "scorer": str(repo / "scripts/personamem_v2/pm_metric.py"),
         "scorer_sha256": sha256(repo / "scripts/personamem_v2/pm_metric.py"), **summaries,
         "improvement_percentage_points": 100 * (summaries["after"]["accuracy"] - summaries["before"]["accuracy"])})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    score(parser.parse_args(argv).run.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
