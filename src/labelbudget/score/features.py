"""The four confidence features of PLAN.md section 5."""

import math
from typing import Any

from labelbudget.generate.client import read_answer
from labelbudget.generate.prompts import final_answer
from labelbudget.grade.graders import same_answer

FEATURES = ("mean_logprob", "min_logprob", "agreement", "self_check")


def self_check_probability(raw: dict[str, Any]) -> float:
    """Total probability of first tokens reading "yes", such as "Yes" and " yes"."""
    first = raw["choices"][0]["logprobs"]["content"][0]
    return min(
        1.0,
        sum(
            math.exp(t["logprob"])
            for t in first["top_logprobs"]
            if t["token"].strip().lower() == "yes"
        ),
    )


def features(
    greedy: dict[str, Any], samples: list[dict[str, Any]], self_check: dict[str, Any]
) -> dict[str, float]:
    answer = read_answer(greedy)
    # The end-of-answer token counts, by the owner's decision (docs/decisions.md).
    logprobs = [t.logprob for t in answer.tokens]
    final = final_answer(answer.text)
    agree = [same_answer(final, final_answer(read_answer(s).text)) for s in samples]
    return {
        "mean_logprob": sum(logprobs) / len(logprobs),
        "min_logprob": min(logprobs),
        "agreement": sum(agree) / len(agree),
        "self_check": self_check_probability(self_check),
    }
