"""Prompts. Change PROMPT_VERSION with any edit, so old and new outputs never mix."""

import re

PROMPT_VERSION = "qa-v2"

Messages = list[dict[str, str]]

# One system prompt per domain. It must not depend on the gold answer of a single question.
_SYSTEM = {
    "finqa": "Answer the question using only the context. First show brief working: copy the "
    "figures you need from the context with their labels and years, then do the calculation step "
    "by step. Use at most 100 words. Then finish with one last line in exactly this form:\n"
    "Answer: <answer>\n"
    "<answer> is one number, or yes or no if the question asks for that. Write percentages with a "
    "% sign and decreases with a minus sign. If the context does not contain the figures you "
    "need, the last line is exactly:\n"
    "Answer: no answer",
    "pubmedqa": "Answer the question using only the context. Reply with the answer only: no "
    "explanation, no working and no full sentence. If the context does not contain the answer, "
    "reply exactly: no answer. Reply with exactly one word: yes, no or maybe.",
}
_FINAL = re.compile(r"^[\s*]*answer\s*:[\s*]*(.*?)[\s*]*$", re.IGNORECASE | re.MULTILINE)
_SELF_CHECK = "Is your answer supported by the context? Reply with exactly one word: yes or no."


def answer_messages(domain: str, question: str, context: str) -> Messages:
    return [
        {"role": "system", "content": _SYSTEM[domain]},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def self_check_messages(messages: Messages, answer: str) -> Messages:
    return [
        *messages,
        {"role": "assistant", "content": answer},
        {"role": "user", "content": _SELF_CHECK},
    ]


def final_answer(text: str) -> str:
    """The text after the last "Answer:" line, or the whole reply if there is none."""
    found = _FINAL.findall(text)
    return found[-1] if found else text
