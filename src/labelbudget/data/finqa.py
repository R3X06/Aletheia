"""FinQA: numeric questions over a page of a financial report."""

import json
import re
from pathlib import Path
from typing import Any

from labelbudget.data.schema import Document, Question, Unit


def _text_document(sentences: list[str], first_index: int) -> Document:
    units = [Unit(id=f"text_{first_index + i}", text=s.strip()) for i, s in enumerate(sentences)]
    return Document(units=tuple(u for u in units if re.search(r"\w", u.text)))


def _to_question(item: dict[str, Any]) -> Question:
    before, after, qa = item["pre_text"], item["post_text"], item["qa"]
    rows = [Unit(id=f"table_{i}", text=" | ".join(r)) for i, r in enumerate(item["table"])]
    documents = (
        _text_document(before, 0),
        Document(header=rows[0], units=tuple(rows[1:])),
        _text_document(after, len(before)),
    )
    # exe_ans is the computed value, answer the annotator's rounded text. A few disagree.
    gold = (str(qa["exe_ans"]), qa["answer"].strip())
    return Question(
        domain="finqa",
        family="finance",
        question_id=item["id"],
        question=qa["question"].strip(),
        documents=tuple(d for d in documents if d.units),
        gold_answers=tuple(g for g in gold if g),
        answer_type="yes_no" if qa["exe_ans"] in ("yes", "no") else "number",
        answerable=True,
        evidence=tuple(qa["gold_inds"]),
    )


def load(path: Path) -> list[Question]:
    return [_to_question(item) for item in json.loads(path.read_text(encoding="utf-8"))]
