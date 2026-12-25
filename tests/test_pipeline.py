"""Generation, resume, scoring and reporting against a fake llama-server."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from labelbudget.config import ExperimentConfig, Generation, ModelConfig, ModelFile, Server
from labelbudget.data.prepare import prepared_path
from labelbudget.data.schema import Document, Question, Unit
from labelbudget.evaluate.pilot import coverages, go_check, report_run
from labelbudget.generate.client import NEUTRAL_SAMPLING, LlamaClient
from labelbudget.generate.runner import read_generations, run_generation
from labelbudget.grade.run import grade_run
from labelbudget.methods.base import DomainData
from labelbudget.score.combine import (
    FeatureTable,
    cross_fitted_source_scores,
    held_out_scores,
)
from labelbudget.score.features import features, self_check_probability
from labelbudget.score.run import read_scores, score_run

QUESTIONS_PER_DOMAIN = 12


def reply(text: str, logprob: float, top: list[tuple[str, float]] | None = None) -> dict[str, Any]:
    tops = [{"token": t, "logprob": p} for t, p in top or []]
    end = [] if top else [{"token": "", "logprob": -0.5, "top_logprobs": []}]
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
                "logprobs": {
                    "content": [{"token": text, "logprob": logprob, "top_logprobs": tops}, *end]
                },
            }
        ]
    }


class FakeServer:
    """Answers every even question correctly and confidently, and odd ones wrongly."""

    def __init__(self, model: Path, fail_after: int | None = None) -> None:
        self.model = model
        self.fail_after = fail_after
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"model_path": str(self.model), "build_info": "b1"})
        body = json.loads(request.content)
        if self.fail_after is not None and len(self.requests) >= self.fail_after:
            raise httpx.ConnectError("server killed")
        self.requests.append(body)
        n = int(body["messages"][1]["content"].rsplit("item ", 1)[1].rstrip("?"))
        good = n % 2 == 0
        if len(body["messages"]) == 4:
            p = 0.9 if good else 0.3
            tops = [("Yes", math.log(p)), ("no", math.log(1 - p))]
            return httpx.Response(200, json=reply("Yes", math.log(p), tops))
        text = str(n) if good or body["temperature"] == 0 else str(n + body["seed"])
        return httpx.Response(200, json=reply(text, -0.1 if good else -2.0 - n / 10))

    def client(self) -> LlamaClient:
        return LlamaClient(httpx.Client(transport=httpx.MockTransport(self), base_url="http://x"))


@pytest.fixture(autouse=True)
def fixed_git_state(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("generate.runner", "evaluate.pilot"):
        monkeypatch.setattr(f"labelbudget.{module}.git_state", lambda _: {"commit": "c"})


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"weights")
    return path


@pytest.fixture
def model_config() -> ModelConfig:
    sha = hashlib.sha256(b"weights").hexdigest()
    return ModelConfig(
        model=ModelFile(repo="r", revision="v", filename="m.gguf", sha256=sha),
        server=Server(base_url="http://x", timeout_seconds=1),
        generation=Generation(seed=1000, max_tokens=8, top_logprobs=5),
    )


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    datasets = [
        {"name": n, "url": "u", "sha256": "0" * 64, "path": "p", "questions": 1}
        for n in ("finqa", "pubmedqa")
    ]
    return ExperimentConfig.model_validate(
        {
            "name": "t", "seed": 1, "model_config_path": "m", "prepared_dir": tmp_path / "prepared",
            "concurrency": 2, "shard_size": 4, "cache_prompt": True, "check_per_domain": 5,
            "retrieval": {"top_k": 2, "max_words": 50},
            "sampling": {"samples": 5, "temperature": 0.7}, "datasets": datasets,
        }
    )  # fmt: skip


@pytest.fixture
def questions(config: ExperimentConfig) -> list[Question]:
    result = []
    for domain in ("finqa", "pubmedqa"):
        rows = [
            Question(
                domain=domain, family="f", question_id=f"{domain}-{i}", question=f"item {i}?",
                documents=(Document(units=(Unit(id="u", text=f"about {i}"),)),),
                gold_answers=(str(i if i % 2 == 0 else 10**6),),
                answer_type="number", answerable=True, evidence=("u",),
            )
            for i in range(QUESTIONS_PER_DOMAIN)
        ]  # fmt: skip
        path = prepared_path(config, domain)
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(q.model_dump_json() + "\n" for q in rows), encoding="utf-8")
        result += rows
    return result


def test_killed_run_resumes_without_repeating_saved_questions(
    tmp_path: Path, config: ExperimentConfig, model_config: ModelConfig,
    questions: list[Question], model: Path,
) -> None:  # fmt: skip
    runs = tmp_path / "runs"
    dying = FakeServer(model, fail_after=60)  # 7 calls per question, 4 questions per shard
    with pytest.raises(httpx.ConnectError):
        run_generation(dying.client(), config, model_config, questions, "cpu", None, runs)
    [run_dir] = runs.iterdir()
    saved = {r["key"] for r in read_generations(run_dir)}
    assert len(saved) == 8

    server = FakeServer(model)
    run_generation(server.client(), config, model_config, questions, "cpu", run_dir)
    rows = read_generations(run_dir)
    assert len(rows) == len(questions)
    assert saved < {r["key"] for r in rows}
    assert len(server.requests) == 7 * (len(questions) - 8)

    again = FakeServer(model)
    run_generation(again.client(), config, model_config, questions, "cpu", run_dir)
    assert again.requests == []


def test_resume_refuses_changed_settings(
    tmp_path: Path, config: ExperimentConfig, model_config: ModelConfig,
    questions: list[Question], model: Path,
) -> None:  # fmt: skip
    client = FakeServer(model).client()
    run = run_generation(client, config, model_config, questions[:1], "cpu", None, tmp_path / "r")
    with pytest.raises(ValueError, match="backend changed"):
        run_generation(client, config, model_config, questions, "cuda", run)
    changed = config.model_copy(update={"cache_prompt": False})
    with pytest.raises(ValueError, match="config changed"):
        run_generation(client, changed, model_config, questions, "cpu", run)


def test_requests_for_one_question(
    tmp_path: Path, config: ExperimentConfig, model_config: ModelConfig,
    questions: list[Question], model: Path,
) -> None:  # fmt: skip
    server = FakeServer(model)
    run_generation(
        server.client(), config, model_config, questions[:1], "cpu", None, tmp_path / "r"
    )
    greedy, *samples, check = server.requests
    assert greedy["temperature"] == 0.0
    assert [(s["temperature"], s["seed"]) for s in samples] == [(0.7, 1001 + i) for i in range(5)]
    assert all(r[k] == v for r in server.requests for k, v in NEUTRAL_SAMPLING.items())
    assert check["max_tokens"] == 1
    assert check["messages"][:2] == greedy["messages"]
    assert check["messages"][2] == {"role": "assistant", "content": "0"}


def test_grade_score_and_report(
    tmp_path: Path, config: ExperimentConfig, model_config: ModelConfig,
    questions: list[Question], model: Path,
) -> None:  # fmt: skip
    client = FakeServer(model).client()
    run = run_generation(client, config, model_config, questions, "cpu", None, tmp_path / "r")
    sheet = grade_run(config, run) / "hand_check.csv"
    assert len(sheet.read_text(encoding="utf-8-sig").splitlines()) == 11
    scores = read_scores(score_run(run))
    assert min(r.score for r in scores if r.correct) > max(r.score for r in scores if not r.correct)

    out = report_run(run, None)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for domain in summary["domains"].values():
        assert domain["accuracy"] == 0.5
        assert domain["all_evidence_retrieved_rate"] == 1.0
        assert domain["score"]["best_coverage_within_limit"] == 0.5
    assert summary["timing"]["seconds_per_question"].keys() == {"finqa", "pubmedqa"}
    assert summary["timing"]["full_run_hours"] > 0
    assert (out / "risk_coverage.png").stat().st_size > 0


def test_features_include_the_end_token() -> None:
    result = features(
        reply("5", -0.1), [reply("5.0", -1.0), reply("6", -1.0)], reply("Yes", 0.0, [("Yes", 0.0)])
    )
    assert result == pytest.approx(
        {"mean_logprob": -0.3, "min_logprob": -0.5, "agreement": 0.5, "self_check": 1.0}
    )


def test_self_check_adds_up_spellings_of_yes() -> None:
    tops = [("Yes", math.log(0.5)), (" yes", math.log(0.2)), ("No", math.log(0.3))]
    assert self_check_probability(reply("Yes", 0.0, tops)) == pytest.approx(0.7)
    assert self_check_probability(reply("No", 0.0, [("No", 0.0)])) == 0.0


def make_tables(domains: int) -> dict[str, FeatureTable]:
    rng = np.random.default_rng(0)
    tables = {}
    for i in range(domains):
        x = rng.normal(size=(200, 4))
        tables[f"d{i}"] = FeatureTable(x, rng.random(200) < 1 / (1 + np.exp(-2 * x[:, 0])))
    return tables


def test_held_out_labels_never_affect_held_out_scores() -> None:
    tables = make_tables(3)
    before = held_out_scores(tables, "d0")
    tables["d0"] = FeatureTable(tables["d0"].features, ~tables["d0"].correct)
    assert np.array_equal(before, held_out_scores(tables, "d0"))
    assert ((before >= 0) & (before <= 1)).all()


def test_cross_fitting_ignores_each_source_domains_own_labels() -> None:
    tables = make_tables(3)
    before = cross_fitted_source_scores(tables, "d0")
    assert before.keys() == {"d1", "d2"}
    tables["d1"] = FeatureTable(tables["d1"].features, ~tables["d1"].correct)
    after = cross_fitted_source_scores(tables, "d0")
    assert np.array_equal(before["d1"], after["d1"])
    assert not np.array_equal(before["d2"], after["d2"])


def test_go_check_ignores_thresholds_below_minimum_coverage() -> None:
    # The single best answer is right, but by 20% coverage half the accepted ones are wrong.
    errors = np.array([0, 1] + [1] * 8, dtype=bool)
    domain = DomainData("d", np.arange(10, 0, -1).astype(float), errors)
    assert coverages(domain)[:2] == pytest.approx([0.1, 0.2])
    assert go_check(domain) == {
        "go": False,
        "best_coverage_within_limit": None,
        "lowest_risk_at_min_coverage": 0.5,
    }
