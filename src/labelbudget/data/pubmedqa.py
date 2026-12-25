"""PubMedQA (human-labelled set): yes / no / maybe questions over an abstract."""

import json
from pathlib import Path

from labelbudget.data.schema import Document, Question, Unit


def load(path: Path) -> list[Question]:
    # LONG_ANSWER is the paper's conclusion and gives the answer away, so it is never loaded.
    return [
        Question(
            domain="pubmedqa",
            family="biomedical",
            question_id=pmid,
            question=item["QUESTION"].strip(),
            documents=(
                Document(
                    units=tuple(
                        Unit(id=f"context_{i}", text=text.strip())
                        for i, text in enumerate(item["CONTEXTS"])
                    )
                ),
            ),
            gold_answers=(item["final_decision"],),
            answer_type="yes_no_maybe",
            answerable=True,
            evidence=None,
        )
        for pmid, item in json.loads(path.read_text(encoding="utf-8")).items()
    ]
