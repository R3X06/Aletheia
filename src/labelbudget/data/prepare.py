"""Fetch pinned raw files, sample questions with a fixed seed and save the common schema."""

import os
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np

from labelbudget.config import DatasetConfig, ExperimentConfig
from labelbudget.data import finqa, pubmedqa
from labelbudget.data.schema import Question
from labelbudget.runlog import sha256_file

LOADERS: dict[str, Callable[[Path], list[Question]]] = {
    "finqa": finqa.load,
    "pubmedqa": pubmedqa.load,
}


def fetch(dataset: DatasetConfig) -> Path:
    """Return the raw file, downloading it if missing. Always checks the pinned hash."""
    if not dataset.path.exists():
        dataset.path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(dataset.url, follow_redirects=True, timeout=120).raise_for_status()
        dataset.path.write_bytes(response.content)
    if (actual := sha256_file(dataset.path)) != dataset.sha256:
        raise ValueError(f"{dataset.path}: SHA-256 {actual} does not match the config")
    return dataset.path


def sample_questions(questions: list[Question], n: int, seed: int, skip: int = 0) -> list[Question]:
    """The n after the first `skip` of a seeded shuffle. Smaller samples are prefixes of larger."""
    if skip + n > len(questions):
        raise ValueError(f"asked for {n} of {len(questions)} questions, skipping {skip}")
    order = np.random.default_rng(seed).permutation(len(questions))
    return [questions[i] for i in order[skip : skip + n]]


def prepared_path(config: ExperimentConfig, domain: str) -> Path:
    return config.prepared_dir / f"{domain}.jsonl"


def prepare(config: ExperimentConfig, limit: int | None) -> None:
    for dataset in config.datasets:
        questions = LOADERS[dataset.name](fetch(dataset))
        n = limit or dataset.questions
        chosen = sample_questions(questions, n, config.seed, dataset.skip)
        path = prepared_path(config, dataset.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            "".join(q.model_dump_json() + "\n" for q in chosen), encoding="utf-8", newline="\n"
        )
        os.replace(temporary, path)
        print(f"{dataset.name}: {len(chosen)} of {len(questions)} questions -> {path}")


def load_prepared(config: ExperimentConfig, limit: int | None = None) -> list[Question]:
    """All prepared questions, or the first `limit` of each domain."""
    questions: list[Question] = []
    for dataset in config.datasets:
        lines = prepared_path(config, dataset.name).read_text(encoding="utf-8").splitlines()
        questions += [Question.model_validate_json(line) for line in lines[:limit]]
    return questions
