"""Application configuration and environment diagnostics."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_COMMON_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)

_COMMON_POPPLER_DIRS = (
    Path(r"C:\poppler\Library\bin"),
    Path(r"C:\poppler\bin"),
    Path(r"C:\Program Files\poppler\Library\bin"),
    Path(r"C:\Program Files\poppler\bin"),
)


class Settings(BaseSettings):
    """Runtime settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str | None = Field(default=None)
    gemini_api_key: str | None = Field(default=None)

    gemini_text_model: str = "gemini-3.5-flash-lite"
    gemini_vision_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-2.5-flash", "gemini-3.8-flash"]
    )
    gemini_embed_model: str = "gemini-embedding-001"
    temperature: float = 0.0
    request_timeout: int = 60

    chroma_dir: Path = Path("./chroma_db")
    docstore_dir: Path = Path("./docstore")
    collection_name: str = "multi_modal_rag"
    retrieval_k: int = 4

    pdf_extractor: Literal["auto", "unstructured", "pymupdf"] = "auto"
    max_image_dim: int = 1024
    min_image_bytes: int = 1024
    summarize_concurrency: int = 4
    max_chunk_chars: int = 10000
    combine_text_under_n_chars: int = 2000
    new_after_n_chars: int = 6000

    poppler_path: str | None = None
    tesseract_cmd: str | None = None

    @model_validator(mode="after")
    def _sync_api_keys(self) -> Settings:
        """Accept either GOOGLE_API_KEY or GEMINI_API_KEY interchangeably."""
        key = (
            self.google_api_key
            or self.gemini_api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        if key and key != "your_gemini_api_key_here":
            self.google_api_key = key
            self.gemini_api_key = key
        else:
            self.google_api_key = None
            self.gemini_api_key = None
        return self

    def require_api_key(self) -> str:
        """Return a configured Gemini API key or raise a clear setup error."""
        if not self.google_api_key:
            msg = (
                "Gemini API key not found. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
                "in your environment or in a .env file."
            )
            raise ValueError(msg)
        return self.google_api_key


def load_settings(**overrides: Any) -> Settings:
    """Load settings from `.env` and environment variables with optional overrides."""
    return Settings(**overrides)


def find_tesseract(explicit_path: str | None = None) -> str | None:
    """Locate the Tesseract OCR executable if available."""
    if explicit_path and Path(explicit_path).is_file():
        return explicit_path
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _COMMON_TESSERACT_PATHS:
        if candidate.is_file():
            return str(candidate)
    return None


def find_poppler(explicit_dir: str | None = None) -> str | None:
    """Locate the Poppler bin directory containing `pdftoppm` if available."""
    if explicit_dir and (Path(explicit_dir) / "pdftoppm.exe").is_file():
        return explicit_dir
    if explicit_dir and (Path(explicit_dir) / "pdftoppm").is_file():
        return explicit_dir
    found = shutil.which("pdftoppm")
    if found:
        return str(Path(found).parent)
    for candidate in _COMMON_POPPLER_DIRS:
        if (candidate / "pdftoppm.exe").is_file():
            return str(candidate)
    return None


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_doctor(settings: Settings | None = None) -> dict[str, Any]:
    """Inspect runtime prerequisites and return a diagnostic summary."""
    cfg = settings or load_settings()
    tesseract = find_tesseract(cfg.tesseract_cmd)
    poppler = find_poppler(cfg.poppler_path)
    return {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "api_key_configured": bool(cfg.google_api_key),
        "gemini_text_model": cfg.gemini_text_model,
        "gemini_vision_model": cfg.gemini_vision_model,
        "gemini_embed_model": cfg.gemini_embed_model,
        "pdf_extractor": cfg.pdf_extractor,
        "tesseract_path": tesseract,
        "poppler_bin_dir": poppler,
        "pymupdf_installed": _has_module("pymupdf"),
        "unstructured_installed": _has_module("unstructured"),
        "chroma_dir": str(cfg.chroma_dir),
        "docstore_dir": str(cfg.docstore_dir),
    }
