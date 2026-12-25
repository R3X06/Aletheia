"""Score a graded run: each domain by a model fitted on the other domains."""

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from labelbudget.generate.runner import read_generations
from labelbudget.grade.run import latest_output, new_output, read_grades, write_rows
from labelbudget.score.combine import FeatureTable, held_out_scores
from labelbudget.score.features import FEATURES, features


class ScoredRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    domain: str
    question_id: str
    correct: bool
    features: dict[str, float]
    score: float


def score_run(run_dir: Path) -> Path:
    correct = {
        (r.domain, r.question_id): r.grade.correct
        for r in read_grades(latest_output(run_dir, "grades"))
    }
    by_domain: dict[str, list[tuple[str, dict[str, float]]]] = {}
    for row in read_generations(run_dir):
        values = features(
            json.loads(row["greedy"]),
            [json.loads(s) for s in row["samples"]],
            json.loads(row["self_check"]),
        )
        by_domain.setdefault(row["domain"], []).append((row["question_id"], values))
    tables = {
        domain: FeatureTable(
            np.array([[values[f] for f in FEATURES] for _, values in rows]),
            np.array([correct[domain, qid] for qid, _ in rows]),
        )
        for domain, rows in by_domain.items()
    }
    scored = [
        ScoredRow(
            domain=domain,
            question_id=qid,
            correct=correct[domain, qid],
            features=values,
            score=float(score),
        )
        for domain, rows in by_domain.items()
        for (qid, values), score in zip(rows, held_out_scores(tables, domain), strict=True)
    ]
    out = new_output(run_dir, "scores")
    write_rows(out / "scores.jsonl", scored)
    print(f"{len(scored)} scored -> {out}")
    return out


def read_scores(directory: Path) -> list[ScoredRow]:
    lines = (directory / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    return [ScoredRow.model_validate_json(line) for line in lines]
