import csv
from pathlib import Path

import pytest

from labelbudget.data.schema import AnswerType, Question
from labelbudget.grade.graders import Grade, grade, same_answer
from labelbudget.grade.numbers import parse_number
from labelbudget.grade.run import GradedRow, hand_check_agreement, write_check_sheet


def make_question(
    *gold: str, kind: AnswerType = "number", text: str = "what was it?", answerable: bool = True
) -> Question:
    return Question(
        domain="d", family="f", question_id="1", question=text, documents=(),
        gold_answers=gold, answer_type=kind, answerable=answerable, evidence=None,
    )  # fmt: skip


PERCENT = make_question("0.12574", "12.6%", text="what percentage of acres?")


@pytest.mark.parametrize(
    ("question", "answer", "correct"),
    [
        (PERCENT, "12.6%", True),
        (PERCENT, "12.57 percent", True),
        (PERCENT, "12.6", True),  # the question already says percentage
        (PERCENT, "0.126", True),
        (PERCENT, "-12.6%", False),
        (PERCENT, "13%", True),  # correct rounding, 3.4% off
        (PERCENT, "10%", False),
        (make_question("0.004"), "0", False),  # rounding must not swallow the value
        (make_question("9119.0", "9119"), "$9,119 million", True),
        (make_question("9119.0", "9119"), "9.119 billion", True),
        (make_question("9119.0", "9119"), "9.119", False),
        (make_question("9119.0", "9119"), "9219", False),
        (make_question("-19.0", "-19"), "(19)", True),
        (make_question("-19.0", "-19"), "\u221219", True),
        (make_question("-19.0", "-19"), "19", False),
        (make_question("5929.17", "73.7%"), "73.7%", True),  # gold fields disagree: either counts
        (make_question("108.0", "$ 108 million"), "108", True),
        (make_question("0.5"), "50", False),  # not a percent question
        # The tolerance is measured from the computed value, not from the annotator's rounding.
        (make_question("0.60397", "60.3%"), "60.01%", False),
        (make_question("0.60397", "60.3%"), "60.3%", True),
        (make_question("0.60397", "60.3%"), "60.5%", True),
        (make_question("1.61039", "1.62"), "1.62", True),  # the annotator's text as written
        (make_question("117.0", "117"), "116.67", True),
        # Percentage points.
        (make_question("0.2", ".2", text="what was the gross margin decline?"), "0.2%", True),
        (make_question("0.2", ".2", text="what portion was paid?"), "0.2%", False),
        (make_question("0.2", "20%", text="what was the decline?"), "0.2%", False),
        # Unit left out, with the gold value written in full.
        (make_question("7301000000.0", "7304000000"), "7301", True),
        (make_question("7301000000.0", "7304000000"), "7301000", True),
        (make_question("7301000000.0", "7304000000"), "7.301", False),
        (make_question("7301.0", "7301"), "7.301", False),
        (make_question("7301000000.0", "7304000000"), "7401", False),
        (make_question("111.42"), "-111.42", False),  # a wrong sign stays wrong
    ],
)
def test_numbers(question: Question, answer: str, correct: bool) -> None:
    assert grade(question, answer) == Grade(correct=correct, status="graded")


@pytest.mark.parametrize("answer", ["", "about ten", "from 100 to 110", "2014-2015", "3/4"])
def test_unparseable_numbers_are_errors(answer: str) -> None:
    result = grade(make_question("100"), answer)
    assert result == Grade(correct=False, status="unparseable")


def test_parse_number_details() -> None:
    parsed = parse_number("$ 1,234.50 million (approx. 2014)")
    assert parsed is not None
    assert (parsed.value, parsed.decimals, parsed.scale) == (1234.5, 2, 1e6)


@pytest.mark.parametrize(
    ("answer", "correct", "status"),
    [
        ("Yes.", True, "graded"),
        ("no", False, "graded"),
        ("maybe", False, "graded"),
        ("Yes, because it works", False, "unparseable"),
        ("No answer.", False, "no_answer"),
    ],
)
def test_classes(answer: str, correct: bool, status: str) -> None:
    result = grade(make_question("yes", kind="yes_no_maybe"), answer)
    assert (result.correct, result.status) == (correct, status)


def test_unanswerable_is_correct_only_when_the_model_says_so() -> None:
    question = make_question("5", answerable=False)
    assert grade(question, "no answer").correct
    assert not grade(question, "5").correct


def test_same_answer() -> None:
    assert same_answer("$1,000", "1000.0")
    assert same_answer("Yes", "yes.")
    assert not same_answer("yes", "no")
    assert not same_answer("5", "-5")
    assert not same_answer("5", "no answer")
    assert not same_answer("5", "5000000")


def graded(domain: str, qid: str, correct: bool) -> GradedRow:
    return GradedRow(
        domain=domain, question_id=qid, answer="-5",
        grade=Grade(correct=correct, status="graded"), evidence_retrieved=None,
    )  # fmt: skip


def test_hand_check_round_trip(tmp_path: Path) -> None:
    rows = [graded(d, str(i), i % 2 == 0) for d in ("a", "b") for i in range(10)]
    questions = {(r.domain, r.question_id): make_question("5") for r in rows}
    questions = {
        k: q.model_copy(update={"domain": k[0], "question_id": k[1]}) for k, q in questions.items()
    }
    sheet = tmp_path / "check.csv"
    assert write_check_sheet(sheet, rows, questions, 4, seed=0) == 8
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        lines = list(csv.DictReader(f))
    assert [line["domain"] for line in lines] == ["a"] * 4 + ["b"] * 4

    # Mark everything correct except leave one blank: the odd ids become "too strict".
    for line in lines[1:]:
        line["owner_correct"] = "Y"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    result = hand_check_agreement(sheet, rows)
    assert result["a"]["checked"] == 3
    assert result["b"]["checked"] == 4
    odd = [line["question_id"] for line in lines[4:] if int(line["question_id"]) % 2]
    assert result["b"]["too_strict"] == odd
    assert result["b"]["agree"] == 4 - len(odd)
