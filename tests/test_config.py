from pathlib import Path

import pytest
from pydantic import ValidationError

from labelbudget.config import load_model_config

CONFIG = Path(__file__).parents[1] / "configs" / "model.toml"


def test_repository_config_is_valid() -> None:
    assert load_model_config(CONFIG).model.filename.endswith("Q4_K_M.gguf")


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    text = CONFIG.read_text(encoding="utf-8")
    bad.write_text(text.replace("max_tokens", "max_tokns"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_model_config(bad)
