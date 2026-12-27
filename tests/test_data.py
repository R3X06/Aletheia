import json
from pathlib import Path

import pytest

from labelbudget.config import DatasetConfig, load_experiment_config
from labelbudget.data import finqa, pubmedqa
from labelbudget.data.prepare import fetch, sample_questions
from labelbudget.data.schema import Document, Question, Unit
from labelbudget.retrieval.bm25 import bm25_scores, chunk_document, evidence_retrieved, retrieve

FINQA_ITEM = {
    "id": "X/2015/page_1.pdf-1",
    "pre_text": ["revenue grew in 2015 .", "."],
    "table": [["", "2015", "2014"], ["revenue", "110", "100"], ["cost", "60", "50"]],
    "post_text": ["see note 4 ."],
    "qa": {
        "question": "what was the percent change in revenue?",
        "answer": "10%",
        "exe_ans": 0.1,
        "gold_inds": {"table_1": "...", "text_2": "..."},
    },
}


def load_one(tmp_path: Path, content: object, loader: object) -> Question:
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    [question] = loader(path)  # type: ignore[operator]
    return question


def test_finqa_unit_ids_match_the_dataset_numbering(tmp_path: Path) -> None:
    q = load_one(tmp_path, [FINQA_ITEM], finqa.load)
    units = {u.id: u.text for d in q.documents for u in d.units}
    assert units == {
        "text_0": "revenue grew in 2015 .",
        "table_1": "revenue | 110 | 100",
        "table_2": "cost | 60 | 50",
        "text_2": "see note 4 .",  # the bare "." is dropped but still counted
    }
    assert q.documents[1].header == Unit(id="table_0", text=" | 2015 | 2014")
    assert q.gold_answers == ("0.1", "10%")
    assert evidence_retrieved(q, retrieve(q, 5, 100).unit_ids)
    assert not evidence_retrieved(q, ("table_1",))


def test_pubmedqa_never_loads_the_conclusion(tmp_path: Path) -> None:
    item = {
        "QUESTION": "Does it work?",
        "CONTEXTS": ["We tested it.", "Results varied."],
        "LONG_ANSWER": "SECRET conclusion",
        "final_decision": "maybe",
    }
    q = load_one(tmp_path, {"123": item}, pubmedqa.load)
    assert "SECRET" not in q.model_dump_json()
    assert q.gold_answers == ("maybe",)
    assert evidence_retrieved(q, ()) is None


def test_sampling_is_seeded_and_nested(tmp_path: Path) -> None:
    base = load_one(tmp_path, [FINQA_ITEM], finqa.load)
    questions = [base.model_copy(update={"question_id": str(i)}) for i in range(50)]
    ten = sample_questions(questions, 10, seed=1)
    assert ten == sample_questions(questions, 20, seed=1)[:10]
    assert ten != sample_questions(questions, 10, seed=2)
    assert ten + sample_questions(questions, 10, seed=1, skip=10) == sample_questions(
        questions, 20, seed=1
    )
    with pytest.raises(ValueError):
        sample_questions(questions, 10, seed=1, skip=41)
    with pytest.raises(ValueError, match="51 of 50"):
        sample_questions(questions, 51, seed=1)


def test_fetch_rejects_a_changed_file(tmp_path: Path) -> None:
    path = tmp_path / "raw.json"
    path.write_text("changed", encoding="utf-8")
    dataset = DatasetConfig(name="x", url="http://x", sha256="0" * 64, path=path, questions=1)
    with pytest.raises(ValueError, match="does not match"):
        fetch(dataset)


def test_chunks_repeat_the_table_header_and_respect_the_size() -> None:
    rows = tuple(Unit(id=f"table_{i}", text=f"row {i} a b") for i in range(1, 5))
    chunks = chunk_document(Document(header=Unit(id="table_0", text="head"), units=rows), 8)
    assert [c.unit_ids for c in chunks] == [
        ("table_0", "table_1", "table_2"),
        ("table_0", "table_3", "table_4"),
    ]
    assert all(c.text.startswith("head\n") for c in chunks)


def test_bm25_prefers_rare_matching_terms() -> None:
    scores = bm25_scores("net debt", ["net sales net sales", "total debt", "net income", "net tax"])
    assert max(range(4), key=lambda i: scores[i]) == 1
    assert bm25_scores("zebra", ["a b", "c"]) == [0.0, 0.0]


def test_retrieval_keeps_document_order() -> None:
    units = [Unit(id=str(i), text=t) for i, t in enumerate(["debt", "sky", "net debt debt"])]
    q = Question(
        domain="d", family="f", question_id="1", question="net debt?",
        documents=(Document(units=tuple(units)),), gold_answers=("1",),
        answer_type="number", answerable=True, evidence=None,
    )  # fmt: skip
    assert retrieve(q, k=2, max_words=1).unit_ids == ("0", "2")


def test_pilot_config_is_valid() -> None:
    config = load_experiment_config(Path(__file__).parents[1] / "configs" / "pilot.toml")
    assert [(d.name, d.questions) for d in config.datasets] == [("finqa", 200), ("pubmedqa", 200)]
