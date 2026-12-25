"""Resumable generation. Each shard holds finished questions; a restart skips their keys."""

import hashlib
import json
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from labelbudget.config import ExperimentConfig, Generation, ModelConfig, load_model_config
from labelbudget.data.prepare import load_prepared
from labelbudget.data.schema import Question
from labelbudget.generate.client import LlamaClient, build_request, read_answer
from labelbudget.generate.prompts import PROMPT_VERSION, answer_messages, self_check_messages
from labelbudget.retrieval.bm25 import retrieve
from labelbudget.runlog import git_state, new_run_dir, sha256_file, write_json

SELF_CHECK_TOP_LOGPROBS = 20

SHARD_SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("domain", pa.string()),
        ("question_id", pa.string()),
        ("retrieved_units", pa.list_(pa.string())),
        ("greedy_request", pa.string()),
        ("sample_seeds", pa.list_(pa.int64())),
        ("greedy", pa.string()),
        ("samples", pa.list_(pa.string())),
        ("self_check", pa.string()),
        ("seconds", pa.float64()),
    ]
)


def _dump(value: Any) -> str:  # noqa: ANN401 - any JSON value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def sample_seeds(config: ExperimentConfig, generation: Generation) -> list[int]:
    return [generation.seed + 1 + i for i in range(config.sampling.samples)]


def greedy_request(
    question: Question, context: str, config: ExperimentConfig, generation: Generation
) -> dict[str, Any]:
    return build_request(
        answer_messages(question.domain, question.question, context),
        generation,
        cache_prompt=config.cache_prompt,
    )


def question_key(
    question: Question,
    request: dict[str, Any],
    config: ExperimentConfig,
    generation: Generation,
    model_sha256: str,
) -> str:
    """Hash of the question, model, prompt version and settings."""
    parts = {
        "domain": question.domain,
        "question_id": question.question_id,
        "model": model_sha256,
        "prompt_version": PROMPT_VERSION,
        "greedy_request": request,
        "sample_temperature": config.sampling.temperature,
        "sample_seeds": sample_seeds(config, generation),
    }
    return hashlib.sha256(_dump(parts).encode()).hexdigest()


def generate_question(
    client: LlamaClient,
    question: Question,
    config: ExperimentConfig,
    generation: Generation,
    model_sha256: str,
) -> dict[str, Any]:
    start = time.perf_counter()
    found = retrieve(question, config.retrieval.top_k, config.retrieval.max_words)
    request = greedy_request(question, found.context, config, generation)
    seeds = sample_seeds(config, generation)
    greedy = client.chat(request)
    samples = [
        client.chat({**request, "temperature": config.sampling.temperature, "seed": seed})
        for seed in seeds
    ]
    check = client.chat(
        {
            **request,
            "messages": self_check_messages(request["messages"], read_answer(greedy).text),
            "max_tokens": 1,
            "top_logprobs": SELF_CHECK_TOP_LOGPROBS,
        }
    )
    return {
        "key": question_key(question, request, config, generation, model_sha256),
        "domain": question.domain,
        "question_id": question.question_id,
        "retrieved_units": list(found.unit_ids),
        "greedy_request": _dump(request),
        "sample_seeds": seeds,
        "greedy": _dump(greedy),
        "samples": [_dump(s) for s in samples],
        "self_check": _dump(check),
        "seconds": time.perf_counter() - start,
    }


def write_shard(directory: Path, rows: list[dict[str, Any]]) -> None:
    """Write under a temporary name and rename, so a killed run leaves no partial shard."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}.parquet"
    temporary = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, SHARD_SCHEMA), temporary, compression="zstd")
    os.replace(temporary, path)


def read_generations(run_dir: Path) -> list[dict[str, Any]]:
    paths = sorted((run_dir / "generations").glob("*.parquet"))
    rows = [row for path in paths for row in pq.read_table(path).to_pylist()]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError(f"{run_dir}: duplicate generation keys")
    return rows


def _open_run(run_dir: Path | None, root: Path, name: str, identity: dict[str, Any]) -> Path:
    """Start a run, or resume one whose model, server and settings are identical."""
    if run_dir is None:
        run_dir = new_run_dir(root, name)
        write_json(run_dir / "run.json", identity)
        return run_dir
    saved = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    changed = [k for k in identity.keys() | saved.keys() if identity.get(k) != saved.get(k)]
    if changed:
        raise ValueError(f"cannot resume {run_dir}: {', '.join(sorted(changed))} changed")
    return run_dir


def _batches(items: list[Question], size: int) -> Iterator[list[Question]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def run_generation(
    client: LlamaClient,
    config: ExperimentConfig,
    model_config: ModelConfig,
    questions: list[Question],
    backend: str,
    run_dir: Path | None = None,
    runs_root: Path = Path("runs"),
) -> Path:
    generation = model_config.generation
    props = client.props()
    model_sha256 = sha256_file(Path(props["model_path"]))
    if model_sha256 != model_config.model.sha256:
        raise ValueError(f"model SHA-256 {model_sha256} does not match the config")
    identity = {
        "config": config.model_dump(mode="json"),
        "generation": generation.model_dump(mode="json"),
        "model_sha256": model_sha256,
        "llama_cpp": props["build_info"],
        "backend": backend,
        "prompt_version": PROMPT_VERSION,
    }
    run_dir = _open_run(run_dir, runs_root, config.name, identity)
    print(f"run: {run_dir}", flush=True)

    def key(question: Question) -> str:
        found = retrieve(question, config.retrieval.top_k, config.retrieval.max_words)
        request = greedy_request(question, found.context, config, generation)
        return question_key(question, request, config, generation, model_sha256)

    done = {row["key"] for row in read_generations(run_dir)}
    pending = [q for q in questions if key(q) not in done]
    print(f"{len(questions) - len(pending)} done, {len(pending)} to do", flush=True)

    session = run_dir / "sessions" / f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:6]}"
    session.parent.mkdir(exist_ok=True)
    write_json(
        session.with_suffix(".start.json"),
        {"git": git_state(Path(__file__).parent), "pending": len(pending)},
    )
    start = time.perf_counter()
    finished = 0
    with ThreadPoolExecutor(config.concurrency) as pool:
        for batch in _batches(pending, config.shard_size):
            rows = pool.map(
                lambda q: generate_question(client, q, config, generation, model_sha256), batch
            )
            write_shard(run_dir / "generations", list(rows))
            finished += len(batch)
            rate = (time.perf_counter() - start) / finished
            print(f"{finished}/{len(pending)} saved, {rate:.2f} s per question", flush=True)
    write_json(
        session.with_suffix(".end.json"),
        {"questions": finished, "wall_seconds": time.perf_counter() - start},
    )
    return run_dir


def generate(
    config: ExperimentConfig, backend: str, run_dir: Path | None, limit: int | None
) -> Path:
    model_config = load_model_config(config.model_config_path)
    server = model_config.server
    with httpx.Client(base_url=server.base_url, timeout=server.timeout_seconds) as http:
        questions = load_prepared(config, limit)
        return run_generation(LlamaClient(http), config, model_config, questions, backend, run_dir)
