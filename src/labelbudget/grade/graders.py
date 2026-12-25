"""Grade one answer against the gold answers."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from labelbudget.data.schema import Question
from labelbudget.grade.numbers import numbers_match, parse_number

GRADER_VERSION = "g1"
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
        matched = any(numbers_match(number, g, percent) for g in golds)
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
