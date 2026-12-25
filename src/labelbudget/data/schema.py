"""The common schema of PLAN.md section 4, plus gold evidence for the retrieval check."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

AnswerType = Literal["number", "yes_no", "yes_no_maybe"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Unit(_Frozen):
    """The smallest piece of a document that evidence can point to."""

    id: str
    text: str


class Document(_Frozen):
    units: tuple[Unit, ...]
    header: Unit | None = None  # repeated at the top of every chunk, for tables


class Question(_Frozen):
    domain: str
    family: str
    question_id: str
    question: str
    documents: tuple[Document, ...]
    gold_answers: tuple[str, ...]
    answer_type: AnswerType
    answerable: bool
    evidence: tuple[str, ...] | None  # gold unit ids; None if the dataset has none
