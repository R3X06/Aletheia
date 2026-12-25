"""Minimal llama-server chat client that always returns token log probabilities.

Request fields were checked against llama.cpp's tools/server/README.md and server source.
"""

from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from labelbudget.config import Generation

THINK_TAGS = ("<think>", "</think>")
# With thinking off, Qwen3.5's template pre-fills this empty block in the prompt and
# llama-server echoes it into the content. It is not generated, so it has no logprobs.
EMPTY_THINK_PREFIX = "<think>\n\n</think>\n\n"


class ResponseError(ValueError):
    """The server replied, but the reply breaks a requirement of the experiment."""


class TokenLogprob(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str
    logprob: float


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    finish_reason: str
    tokens: list[TokenLogprob]


# Every sampler except temperature is switched off explicitly. llama-server's defaults are not
# neutral: top_k 40, top_p 0.95, min_p 0.05 and repeat_penalty 1.1, which changes even greedy
# answers that repeat words from the context.
NEUTRAL_SAMPLING: dict[str, Any] = {
    "samplers": ["temperature"],
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
}


def build_request(
    messages: list[dict[str, str]], settings: Generation, cache_prompt: bool = False
) -> dict[str, Any]:
    """A greedy request. For a sampled answer, override temperature and seed."""
    return {
        "messages": messages,
        **NEUTRAL_SAMPLING,
        "temperature": 0.0,
        "seed": settings.seed,
        "max_tokens": settings.max_tokens,
        "logprobs": True,
        "top_logprobs": settings.top_logprobs,
        "chat_template_kwargs": {"enable_thinking": False},
        # "none" leaves any thinking in the content, so parse_answer can detect it
        # instead of the server silently moving it elsewhere.
        "reasoning_format": "none",
        # On by default in llama-server; it may append text to our prompt.
        "prompt_hints": False,
        # Reusing the cache can change logits slightly between runs.
        "cache_prompt": cache_prompt,
    }


def read_answer(raw: dict[str, Any]) -> Answer:
    """Read a chat completion without judging it."""
    choice = raw["choices"][0]
    message = choice["message"]
    text = (message.get("content") or "").removeprefix(EMPTY_THINK_PREFIX)
    entries = (choice.get("logprobs") or {}).get("content") or []
    tokens = [TokenLogprob(token=e["token"], logprob=e["logprob"]) for e in entries]
    return Answer(text=text, finish_reason=choice["finish_reason"], tokens=tokens)


def parse_answer(raw: dict[str, Any]) -> Answer:
    """Validate a chat completion. Raises ResponseError on thinking text or missing logprobs."""
    answer = read_answer(raw)
    if not answer.text.strip():
        raise ResponseError("empty answer")
    if not answer.tokens:
        raise ResponseError("no token log probabilities")
    generated = answer.text + "".join(t.token for t in answer.tokens)
    reasoning = raw["choices"][0]["message"].get("reasoning_content")
    if reasoning or any(tag in generated for tag in THINK_TAGS):
        raise ResponseError("response contains thinking text")
    return answer


class LlamaClient:
    def __init__(self, http: httpx.Client) -> None:
        self._http = http

    def props(self) -> dict[str, Any]:
        """Server properties, including build_info and model_path."""
        return self._get_json(self._http.get("/props"))

    def chat(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the raw response, so callers can save it before parsing."""
        return self._get_json(self._http.post("/v1/chat/completions", json=request))

    @staticmethod
    def _get_json(response: httpx.Response) -> dict[str, Any]:
        response.raise_for_status()
        return response.json()
