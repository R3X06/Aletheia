"""Chunk a question's own documents and keep the k best chunks by BM25."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from labelbudget.data.schema import Document, Question, Unit

K1 = 1.5
B = 0.75


@dataclass(frozen=True)
class Chunk:
    text: str
    unit_ids: tuple[str, ...]


@dataclass(frozen=True)
class Retrieved:
    context: str
    unit_ids: tuple[str, ...]


def chunk_document(document: Document, max_words: int) -> list[Chunk]:
    """Group consecutive units up to max_words. A longer unit becomes its own chunk."""
    groups: list[list[Unit]] = []
    words = 0
    for unit in document.units:
        n = len(unit.text.split())
        if not groups or words + n > max_words:
            groups.append([])
            words = 0
        groups[-1].append(unit)
        words += n
    head = [document.header] if document.header else []
    return [
        Chunk("\n".join(u.text for u in head + group), tuple(u.id for u in head + group))
        for group in groups
    ]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(query: str, texts: list[str]) -> list[float]:
    counts = [Counter(_tokens(t)) for t in texts]
    lengths = [c.total() for c in counts]
    mean_length = sum(lengths) / len(lengths) or 1.0
    scores = [0.0] * len(texts)
    for term in set(_tokens(query)):
        containing = sum(term in c for c in counts)
        idf = math.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        for i, c in enumerate(counts):
            norm = K1 * (1 - B + B * lengths[i] / mean_length)
            scores[i] += idf * c[term] * (K1 + 1) / (c[term] + norm)
    return scores


def retrieve(question: Question, k: int, max_words: int) -> Retrieved:
    """The k best chunks, joined in their original order."""
    chunks = [c for d in question.documents for c in chunk_document(d, max_words)]
    scores = bm25_scores(question.question, [c.text for c in chunks])
    best = sorted(range(len(chunks)), key=lambda i: -scores[i])[:k]
    kept = [chunks[i] for i in sorted(best)]
    unit_ids = dict.fromkeys(u for c in kept for u in c.unit_ids)
    return Retrieved("\n\n".join(c.text for c in kept), tuple(unit_ids))


def evidence_retrieved(question: Question, unit_ids: tuple[str, ...]) -> bool | None:
    """Whether all gold evidence was retrieved; None if the dataset does not say."""
    return None if question.evidence is None else set(question.evidence) <= set(unit_ids)
