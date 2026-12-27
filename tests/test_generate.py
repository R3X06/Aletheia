import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from labelbudget.config import Generation, ModelConfig, ModelFile, Server
from labelbudget.generate.client import (
    LlamaClient,
    ResponseError,
    build_request,
    parse_answer,
)
from labelbudget.generate.prompts import answer_messages, final_answer
from labelbudget.generate.smoke import run_smoke
from labelbudget.runlog import write_json

PUBMEDQA_V1 = "e72249b58dc8d98e22d24a031cfcec8e1a6208ffd158e7b76a686755b00d2f51"
SETTINGS = Generation(seed=1, max_tokens=8, top_logprobs=5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2013: 10\n12 - 10 = 2\nAnswer: 2", "2"),
        ("**Answer:** 12.5%\n", "12.5%"),
        ("Answer: 3\nThat was wrong.\nanswer: no answer", "no answer"),
        ("47", "47"),  # qa-v1 replies, and any without the line, are read whole
        ("The answer: is unclear", "The answer: is unclear"),
        ("Answer:", ""),
    ],
)
def test_final_answer(text: str, expected: str) -> None:
    assert final_answer(text) == expected


def test_pubmedqa_prompt_is_unchanged_from_v1() -> None:
    digest = hashlib.sha256(answer_messages("pubmedqa", "q", "c")[0]["content"].encode())
    assert digest.hexdigest() == PUBMEDQA_V1


def reply(text: str = "Five years", **message: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text, **message},
                "logprobs": {"content": [{"token": text, "logprob": -0.1, "top_logprobs": []}]},
            }
        ]
    }


def make_client(handler: Callable[[httpx.Request], httpx.Response]) -> LlamaClient:
    return LlamaClient(httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x"))


def make_config(sha256: str) -> ModelConfig:
    return ModelConfig(
        model=ModelFile(repo="r", revision="v", filename="m.gguf", sha256=sha256),
        server=Server(base_url="http://x", timeout_seconds=1),
        generation=SETTINGS,
    )


def test_request_is_greedy_with_logprobs_and_no_thinking() -> None:
    request = build_request([{"role": "user", "content": "q"}], SETTINGS)
    assert request["temperature"] == 0.0
    assert request["logprobs"] is True
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["prompt_hints"] is False


def test_parse_returns_text_and_logprobs() -> None:
    answer = parse_answer(reply())
    assert answer.text == "Five years"
    assert answer.tokens[0].logprob == -0.1


@pytest.mark.parametrize(
    "raw",
    [
        reply("<think>hmm</think>Five years"),
        reply("hmm</think>Five years"),
        reply(reasoning_content="hmm"),
    ],
)
def test_thinking_text_is_rejected(raw: dict[str, Any]) -> None:
    with pytest.raises(ResponseError, match="thinking"):
        parse_answer(raw)


def test_prefilled_empty_think_block_is_removed() -> None:
    raw = reply()
    raw["choices"][0]["message"]["content"] = "<think>\n\n</think>\n\nFive years"
    assert parse_answer(raw).text == "Five years"


def test_generated_empty_think_block_is_rejected() -> None:
    with pytest.raises(ResponseError, match="thinking"):
        parse_answer(reply("<think>\n\n</think>\n\nFive years"))


def test_missing_logprobs_are_rejected() -> None:
    raw = reply()
    raw["choices"][0]["logprobs"] = None
    with pytest.raises(ResponseError, match="log prob"):
        parse_answer(raw)


def test_empty_answer_is_rejected() -> None:
    with pytest.raises(ResponseError, match="empty"):
        parse_answer(reply(" "))


def test_saved_output_is_never_overwritten(tmp_path: Path) -> None:
    write_json(tmp_path / "a.json", 1)
    with pytest.raises(FileExistsError):
        write_json(tmp_path / "a.json", 2)


def fake_server(model: Path, raw: dict[str, Any]) -> LlamaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"model_path": str(model), "build_info": "b1-abc"})
        return httpx.Response(200, json=raw)

    return make_client(handler)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"weights")
    return path


@pytest.fixture(autouse=True)
def fixed_git_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "labelbudget.generate.smoke.git_state", lambda _: {"commit": "c", "dirty": False}
    )


def test_smoke_saves_provenance_and_raw_response(tmp_path: Path, model: Path) -> None:
    sha = hashlib.sha256(b"weights").hexdigest()
    _, run_dir = run_smoke(make_config(sha), fake_server(model, reply()), "cpu", tmp_path / "runs")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta == {
        "seed": 1,
        "git": {"commit": "c", "dirty": False},
        "model_sha256": sha,
        "llama_cpp": "b1-abc",
        "backend": "cpu",
        "prompt_version": "smoke-v1",
    }
    assert json.loads((run_dir / "response.json").read_text(encoding="utf-8")) == reply()


def test_smoke_keeps_raw_response_when_parsing_fails(tmp_path: Path, model: Path) -> None:
    sha = hashlib.sha256(b"weights").hexdigest()
    runs = tmp_path / "runs"
    with pytest.raises(ResponseError):
        run_smoke(make_config(sha), fake_server(model, reply("<think>")), "cpu", runs)
    assert len(list(runs.glob("*/response.json"))) == 1


def test_smoke_rejects_wrong_model_file(tmp_path: Path, model: Path) -> None:
    with pytest.raises(ValueError, match="does not match"):
        run_smoke(make_config("0" * 64), fake_server(model, reply()), "cpu", tmp_path / "runs")
