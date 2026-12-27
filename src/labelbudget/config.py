"""Typed configuration loaded from TOML files."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelFile(_Strict):
    repo: str
    revision: str
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Server(_Strict):
    base_url: str
    timeout_seconds: float = Field(gt=0)


class Generation(_Strict):
    seed: int = Field(ge=0)
    max_tokens: int = Field(gt=0)
    top_logprobs: int = Field(ge=1, le=20)


class ModelConfig(_Strict):
    model: ModelFile
    server: Server
    generation: Generation


class DatasetConfig(_Strict):
    name: str
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    path: Path
    questions: int = Field(gt=0)
    skip: int = Field(default=0, ge=0)  # questions already used, in the same seeded order


class Retrieval(_Strict):
    top_k: int = Field(gt=0)
    max_words: int = Field(gt=0)


class Sampling(_Strict):
    samples: int = Field(gt=0)
    temperature: float = Field(gt=0)


class ExperimentConfig(_Strict):
    name: str
    seed: int = Field(ge=0)
    model_config_path: Path
    prepared_dir: Path
    concurrency: int = Field(gt=0)  # keep at or below the server's --parallel
    shard_size: int = Field(gt=0)  # questions lost at most when a run is killed
    cache_prompt: bool
    check_per_domain: int = Field(gt=0)  # grades exported per domain for the hand check
    retrieval: Retrieval
    sampling: Sampling
    datasets: tuple[DatasetConfig, ...]


def load_experiment_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as f:
        return ExperimentConfig.model_validate(tomllib.load(f))


def load_model_config(path: Path) -> ModelConfig:
    with path.open("rb") as f:
        return ModelConfig.model_validate(tomllib.load(f))
