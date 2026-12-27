"""Grade one answer against the gold answers."""

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, ConfigDict

from labelbudget.data.schema import Question
from labelbudget.grade.numbers import (
    RELATIVE_TOLERANCE,
    ROUNDING_LIMIT,
    Number,
    numbers_match,
    parse_number,
)

GRADER_VERSION = "g2"
NO_ANSWER = "no answer"
_LABELS = {"yes_no": {"yes", "no"}, "yes_no_maybe": {"yes", "no", "maybe"}}


class Grade(BaseModel):
    model_config = ConfigDict(frozen=True)

    correct: bool
    status: Literal["graded", "no_answer", "unparseable"]


def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _is_percent_question(question: Question) -> bool:
    return "percent" in question.question.lower() or any("%" in g for g in question.gold_answers)


def _precision(number: Number) -> int:
    return number.decimals + (2 if number.percent else 0)


def _tolerances(golds: list[Number]) -> list[float]:
    """Slack per gold value. A rounded copy of a more precise gold value gets none.

    Otherwise the tolerance would be added on top of the annotator's own rounding.
    """
    return [
        0.0
        if any(
            _precision(other) > _precision(g)
            and numbers_match(replace(g, decimals=9), other, tolerance=ROUNDING_LIMIT)
            for other in golds
        )
        else RELATIVE_TOLERANCE
        for g in golds
    ]


def _readings(question: Question, answer: Number, golds: list[Number]) -> Iterator[Number]:
    """The answer as written, then readings that differ only in how the unit is stated."""
    yield answer
    text = question.question.lower()
    if answer.percent:
        # "0.2%" for a margin falling from 27.5% to 27.3%, where the gold value is 0.2 points.
        fraction = re.search(r"\b(ratio|portion|proportion|share|fraction)\b", text)
        same = len({g.value for g in golds}) == 1
        if same and not fraction and not _is_percent_question(question):
            yield replace(answer, percent=False)
    elif answer.scale == 1.0 and any(abs(g.value) >= 1e6 for g in golds):
        # "7301" from a table in millions, where the gold value is written out in full.
        yield replace(answer, scale=1e3)
        yield replace(answer, scale=1e6)


def grade(question: Question, answer: str) -> Grade:
    text = normalise(answer)
    if text == NO_ANSWER:
        return Grade(correct=not question.answerable, status="no_answer")
    if question.answer_type == "number":
        number = parse_number(answer)
        if number is None:
            return Grade(correct=False, status="unparseable")
        golds = [g for g in map(parse_number, question.gold_answers) if g is not None]
        percent = _is_percent_question(question)
        matched = any(
            numbers_match(reading, g, percent, tolerance)
            for reading in _readings(question, number, golds)
            for g, tolerance in zip(golds, _tolerances(golds), strict=True)
        )
        return Grade(correct=question.answerable and matched, status="graded")
    if text not in _LABELS[question.answer_type]:
        return Grade(correct=False, status="unparseable")
    matched = text in {normalise(g) for g in question.gold_answers}
    return Grade(correct=question.answerable and matched, status="graded")


def same_answer(a: str, b: str) -> bool:
    """Whether two model answers agree. Uses no gold information."""
    x, y = parse_number(a), parse_number(b)
    if x and y:
        return numbers_match(x, y) or numbers_match(y, x)
    return normalise(a) == normalise(b)
