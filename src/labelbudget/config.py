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


def load_model_config(path: Path) -> ModelConfig:
    with path.open("rb") as f:
        return ModelConfig.model_validate(tomllib.load(f))
