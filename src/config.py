"""Shared paths, reproducibility settings and application logging."""

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EXPERIMENTS_DIR = ROOT / "experiments"
PLOTS_DIR = ROOT / "results" / "plots"
DOCS_VERSION = "3.12.8"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_CHUNK_SIZE = 200
DEFAULT_CHUNK_OVERLAP = 40
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Settings:
    seed: int
    log_level: str
    llm_provider: str
    gemini_model: str
    gemini_api_key: str = field(repr=False)
    ollama_model: str = ""
    ollama_url: str = "http://localhost:11434"


def load_settings(env_file: Path = ROOT / ".env") -> Settings:
    """Read optional file settings and prefer exported environment variables."""
    values = {**dotenv_values(env_file, interpolate=False), **os.environ}
    try:
        seed = int(values.get("RANDOM_SEED", DEFAULT_SEED))
    except (TypeError, ValueError) as error:
        raise ValueError("RANDOM_SEED must be an integer") from error
    if not 0 <= seed < 2**32:
        raise ValueError("RANDOM_SEED must be between 0 and 4294967295")
    level = (values.get("LOG_LEVEL") or "INFO").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
    return Settings(
        seed=seed,
        log_level=level,
        llm_provider=values.get("LLM_PROVIDER") or "gemini",
        gemini_model=values.get("GEMINI_MODEL") or "",
        gemini_api_key=values.get("GEMINI_API_KEY") or "",
        ollama_model=values.get("OLLAMA_MODEL") or "",
        ollama_url=(values.get("OLLAMA_URL") or "http://localhost:11434").rstrip("/"),
    )


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch random generators."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
