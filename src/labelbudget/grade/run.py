"""Grade a generation run, and export and read the owner's hand check."""

import csv
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict

from labelbudget.config import ExperimentConfig
from labelbudget.data.prepare import load_prepared
from labelbudget.data.schema import Question
from labelbudget.generate.client import ResponseError, parse_answer, read_answer
from labelbudget.generate.prompts import final_answer
from labelbudget.generate.runner import read_generations
from labelbudget.grade.graders import GRADER_VERSION, Grade, grade
from labelbudget.retrieval.bm25 import evidence_retrieved

CHECK_COLUMNS = ("domain", "question_id", "question", "gold", "answer", "owner_correct", "note")


class GradedRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    domain: str
    question_id: str
    answer: str
    grade: Grade
    evidence_retrieved: bool | None
    grader_version: str = GRADER_VERSION


def new_output(run_dir: Path, kind: str) -> Path:
    """A fresh, time-ordered directory for derived results. Earlier ones are kept."""
    path = run_dir / kind / f"{datetime.now(UTC):%Y%m%dT%H%M%S%f}-{uuid4().hex[:4]}"
    path.mkdir(parents=True)
    return path


def latest_output(run_dir: Path, kind: str) -> Path:
    found = sorted((run_dir / kind).glob("*"))
    if not found:
        raise FileNotFoundError(f"{run_dir} has no {kind} yet")
    return found[-1]


def write_rows(path: Path, rows: list[BaseModel]) -> None:
    text = "".join(r.model_dump_json() + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def grade_row(question: Question, row: dict[str, Any]) -> GradedRow:
    raw = json.loads(row["greedy"])
    answer = read_answer(raw)
    try:
        parse_answer(raw)
        usable = answer.finish_reason == "stop"  # "length" means the answer was cut off
    except ResponseError:
        usable = False
    final = final_answer(answer.text)
    return GradedRow(
        domain=question.domain,
        question_id=question.question_id,
        answer=final,
        grade=grade(question, final) if usable else Grade(correct=False, status="unparseable"),
        evidence_retrieved=evidence_retrieved(question, tuple(row["retrieved_units"])),
    )


def write_check_sheet(
    path: Path, rows: list[GradedRow], questions: dict[tuple[str, str], Question], n: int, seed: int
) -> int:
    """A random sample per domain. Our own grade is left out so it cannot sway the check."""
    by_domain: dict[str, list[GradedRow]] = defaultdict(list)
    for row in rows:
        by_domain[row.domain].append(row)
    rng = np.random.default_rng(seed)
    chosen = [
        group[i]
        for group in by_domain.values()
        for i in sorted(rng.permutation(len(group))[:n].tolist())
    ]
    # utf-8-sig lets Excel recognise the encoding.
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CHECK_COLUMNS)
        for row in chosen:
            q = questions[row.domain, row.question_id]
            gold = " / ".join(q.gold_answers)
            writer.writerow([q.domain, q.question_id, q.question, gold, row.answer, "", ""])
    return len(chosen)


def grade_run(config: ExperimentConfig, run_dir: Path) -> Path:
    questions = {(q.domain, q.question_id): q for q in load_prepared(config)}
    rows = [
        grade_row(questions[r["domain"], r["question_id"]], r) for r in read_generations(run_dir)
    ]
    out = new_output(run_dir, "grades")
    write_rows(out / "grades.jsonl", rows)
    n = write_check_sheet(
        out / "hand_check.csv", rows, questions, config.check_per_domain, config.seed
    )
    print(f"{len(rows)} graded; {n} exported for the hand check -> {out}")
    return out


def read_grades(directory: Path) -> list[GradedRow]:
    lines = (directory / "grades.jsonl").read_text(encoding="utf-8").splitlines()
    return [GradedRow.model_validate_json(line) for line in lines]


def hand_check_agreement(sheet: Path, rows: list[GradedRow]) -> dict[str, dict[str, Any]]:
    """Agreement per domain between the owner's y/n marks and our grades."""
    ours = {(r.domain, r.question_id): r.grade.correct for r in rows}
    result: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"checked": 0, "agree": 0, "too_strict": [], "too_lenient": []}
    )
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        for line in csv.DictReader(f):
            mark = line["owner_correct"].strip().lower()
            if not mark:
                continue
            if mark not in {"y", "n"}:
                raise ValueError(f"{line['question_id']}: owner_correct must be y or n")
            entry = result[line["domain"]]
            grader, owner = ours[line["domain"], line["question_id"]], mark == "y"
            entry["checked"] += 1
            entry["agree"] += grader == owner
            if grader != owner:
                entry["too_strict" if owner else "too_lenient"].append(line["question_id"])
    return dict(result)
