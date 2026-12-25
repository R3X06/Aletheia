"""Prompts. Change PROMPT_VERSION with any edit, so old and new outputs never mix."""

PROMPT_VERSION = "qa-v1"

Messages = list[dict[str, str]]

_SYSTEM = (
    "Answer the question using only the context. Reply with the answer only: no explanation, "
    "no working and no full sentence. If the context does not contain the answer, reply "
    "exactly: no answer."
)
# One instruction per domain. It must not depend on the gold answer of a single question.
_FORMAT = {
    "finqa": "Reply with one number, or with yes or no if the question asks for that. Do any "
    "calculation yourself. Write percentages with a % sign and decreases with a minus sign.",
    "pubmedqa": "Reply with exactly one word: yes, no or maybe.",
}
_SELF_CHECK = "Is your answer supported by the context? Reply with exactly one word: yes or no."


def answer_messages(domain: str, question: str, context: str) -> Messages:
    return [
        {"role": "system", "content": f"{_SYSTEM} {_FORMAT[domain]}"},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def self_check_messages(messages: Messages, answer: str) -> Messages:
    return [
        *messages,
        {"role": "assistant", "content": answer},
        {"role": "user", "content": _SELF_CHECK},
    ]
