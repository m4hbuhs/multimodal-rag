"""Multimodal RAG package powered by Google Gemini, LangChain, and ChromaDB."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from multimodal_rag.chain import build_prompt, build_rag_chains, parse_docs
    from multimodal_rag.config import Settings, load_settings, run_doctor
    from multimodal_rag.ingest import (
        ExtractedElements,
        IngestionResult,
        extract_ai_text,
        extract_pdf_elements,
        ingest_pdf,
    )
    from multimodal_rag.store import MultiModalStore

_EXPORTS = {
    "Settings": ("multimodal_rag.config", "Settings"),
    "load_settings": ("multimodal_rag.config", "load_settings"),
    "run_doctor": ("multimodal_rag.config", "run_doctor"),
    "ExtractedElements": ("multimodal_rag.ingest", "ExtractedElements"),
    "IngestionResult": ("multimodal_rag.ingest", "IngestionResult"),
    "extract_ai_text": ("multimodal_rag.ingest", "extract_ai_text"),
    "extract_pdf_elements": ("multimodal_rag.ingest", "extract_pdf_elements"),
    "ingest_pdf": ("multimodal_rag.ingest", "ingest_pdf"),
    "MultiModalStore": ("multimodal_rag.store", "MultiModalStore"),
    "build_prompt": ("multimodal_rag.chain", "build_prompt"),
    "build_rag_chains": ("multimodal_rag.chain", "build_rag_chains"),
    "parse_docs": ("multimodal_rag.chain", "parse_docs"),
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)


__all__ = list(_EXPORTS)
