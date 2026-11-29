"""Offline checks for the environment and startup path."""

import os
import random
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import DEFAULT_SEED, ROOT, load_settings, set_seed


def test_defaults_without_env_file(tmp_path, monkeypatch):
    for key in ("RANDOM_SEED", "LOG_LEVEL", "LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(key, raising=False)
    settings = load_settings(tmp_path / "missing")
    assert settings.seed == DEFAULT_SEED == 42
    assert settings.log_level == "INFO"
    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key == ""


def test_exported_settings_override_file(tmp_path, monkeypatch):
    local_env = tmp_path / ".env"
    local_env.write_text("RANDOM_SEED=7\nGEMINI_MODEL=test-model\n")
    monkeypatch.setenv("RANDOM_SEED", "13")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    settings = load_settings(local_env)
    assert (settings.seed, settings.gemini_model) == (13, "test-model")
    assert settings.gemini_api_key == "test-placeholder"
    assert "test-placeholder" not in repr(settings)


@pytest.mark.parametrize(("name", "value"), [("RANDOM_SEED", "-1"), ("LOG_LEVEL", "verbose")])
def test_invalid_setting(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv("RANDOM_SEED", "42")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        load_settings(tmp_path / "missing")


def test_seed_repeats_draws():
    def draw():
        return random.random(), np.random.random(), torch.rand(1).item()

    set_seed(DEFAULT_SEED)
    first = draw()
    set_seed(DEFAULT_SEED)
    assert draw() == first


def test_entry_point(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py")],
        cwd=tmp_path,
        env={
            **os.environ,
            "GEMINI_API_KEY": "",
            "LOG_LEVEL": "INFO",
            "LLM_PROVIDER": "gemini",
            "RANDOM_SEED": "42",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Environment ready (Python docs 3.12.8, seed 42, provider gemini)" in result.stderr


def test_dependency_imports():
    for module in ("bs4", "google.genai", "matplotlib.pyplot", "pandas", "rank_bm25"):
        import_module(module)
    # This export loads the encoder stack without downloading model weights.
    encoder = import_module("sentence_transformers").SentenceTransformer
    assert callable(encoder)
