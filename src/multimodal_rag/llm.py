"""Gemini chat instantiation, retry backoff, and automatic model fallback."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from multimodal_rag.config import Settings

logger = logging.getLogger(__name__)

_TRANSIENT_CODES = (429, 500, 502, 503, 504)
_TRANSIENT_MARKERS = (
    "503",
    "504",
    "429",
    "500",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "high demand",
    "temporarily unavailable",
)


def extract_ai_text(response: Any) -> str:
    """Extract clean plain text from string or Gemini block-based AIMessage responses."""
    if isinstance(response, str):
        return response.strip()

    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_type = block.get("type")
                if block_type in (None, "text") and "text" in block:
                    parts.append(str(block["text"]))
        return "\n".join(p for p in parts if p).strip()

    return str(content).strip()


def is_transient_gemini_error(exc: Exception) -> bool:
    """Return True for transient overload, timeout, or quota/rate-limit errors."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _TRANSIENT_CODES:
        return True
    msg = str(exc)
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _supports_custom_temperature(model_name: str) -> bool:
    lower = model_name.lower()
    return not ("flash-lite" in lower or "gemini-4-" in lower)


def _supports_reasoning_effort(model_name: str) -> bool:
    lower = model_name.lower()
    return "gemini-3" in lower or "gemini-4" in lower


def build_gemini_chat(
    model_name: str,
    settings: Settings,
    *,
    max_retries: int = 2,
    reasoning_effort: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a ChatGoogleGenerativeAI client with bounded retries and timeout."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": settings.require_api_key(),
        "max_retries": max_retries,
        "timeout": settings.request_timeout,
    }
    if _supports_custom_temperature(model_name):
        kwargs["temperature"] = settings.temperature
    if reasoning_effort and _supports_reasoning_effort(model_name):
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatGoogleGenerativeAI(**kwargs)


def _candidate_models(primary_model: str, settings: Settings) -> list[str]:
    ordered: list[str] = []
    for name in [primary_model, *settings.gemini_fallback_models]:
        cleaned = name.strip()
        if cleaned and cleaned not in ordered:
            ordered.append(cleaned)
    return ordered


def invoke_with_fallback(
    messages: list[BaseMessage],
    settings: Settings,
    *,
    primary_model: str,
    custom_model: BaseChatModel | None = None,
    model_factory: Callable[[str, Settings], BaseChatModel] | None = None,
    attempts_per_model: int = 2,
    backoff_base_seconds: float = 1.5,
) -> str:
    """Invoke Gemini with retries on transient 429/503/504 errors and model fallback."""
    if custom_model is not None:
        return extract_ai_text(custom_model.invoke(messages))

    factory = model_factory or build_gemini_chat
    candidates = _candidate_models(primary_model, settings)
    last_exc: Exception | None = None

    for model_idx, model_name in enumerate(candidates):
        llm = factory(model_name, settings)
        for attempt in range(attempts_per_model):
            try:
                return extract_ai_text(llm.invoke(messages))
            except Exception as exc:
                last_exc = exc
                if not is_transient_gemini_error(exc):
                    raise
                is_quota = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                logger.warning(
                    "Model %s failed (attempt %d/%d): %s",
                    model_name,
                    attempt + 1,
                    attempts_per_model,
                    str(exc)[:180],
                )
                # Don't burn wait time retrying a quota-exhausted model when fallbacks exist
                if is_quota and model_idx < len(candidates) - 1:
                    break
                if attempt + 1 < attempts_per_model:
                    time.sleep(backoff_base_seconds * (2**attempt))

    assert last_exc is not None
    raise last_exc


def batch_with_fallback(
    messages_batch: list[list[BaseMessage]],
    settings: Settings,
    *,
    primary_model: str,
    custom_model: BaseChatModel | None = None,
    model_factory: Callable[[str, Settings], BaseChatModel] | None = None,
    attempts_per_model: int = 2,
    backoff_base_seconds: float = 1.5,
    reasoning_effort: str | None = None,
) -> list[str]:
    """Run batch Gemini calls with bounded concurrency, retries, and fallback promotion."""
    if not messages_batch:
        return []

    if custom_model is not None:
        responses = custom_model.batch(
            messages_batch,
            config={"max_concurrency": settings.summarize_concurrency},
        )
        return [extract_ai_text(resp) for resp in responses]

    factory = model_factory or (
        lambda name, cfg: build_gemini_chat(name, cfg, reasoning_effort=reasoning_effort)
    )
    candidates = _candidate_models(primary_model, settings)
    state_lock = threading.Lock()
    active_idx = 0

    def _run_one(messages: list[BaseMessage]) -> str:
        nonlocal active_idx
        with state_lock:
            start_idx = active_idx

        last_exc: Exception | None = None
        for idx in range(start_idx, len(candidates)):
            model_name = candidates[idx]
            llm = factory(model_name, settings)
            for attempt in range(attempts_per_model):
                try:
                    text = extract_ai_text(llm.invoke(messages))
                    if idx > start_idx:
                        with state_lock:
                            if idx > active_idx:
                                active_idx = idx
                    return text
                except Exception as exc:
                    last_exc = exc
                    if not is_transient_gemini_error(exc):
                        raise
                    is_quota = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                    logger.warning(
                        "Batch call on %s failed (attempt %d/%d): %s",
                        model_name,
                        attempt + 1,
                        attempts_per_model,
                        str(exc)[:180],
                    )
                    if is_quota and idx < len(candidates) - 1:
                        break
                    if attempt + 1 < attempts_per_model:
                        time.sleep(backoff_base_seconds * (2**attempt))

        assert last_exc is not None
        raise last_exc

    workers = max(1, min(settings.summarize_concurrency, len(messages_batch)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_one, messages_batch))
