"""Multimodal retrieval parsing, prompt construction, and Gemini RAG chains."""

from __future__ import annotations

import base64
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from multimodal_rag.config import Settings, load_settings
from multimodal_rag.ingest import detect_image_mime
from multimodal_rag.llm import invoke_with_fallback

_SYSTEM_INSTRUCTION = (
    "You are a precise multimodal research assistant. Answer the user's question "
    "using only the retrieved text passages, tables, and images provided in the context. "
    "Cite source filenames and page numbers when available. If the context does not "
    "contain enough information to answer, clearly state what is missing."
)


def _looks_like_image_b64(value: str) -> tuple[bool, str]:
    """Verify whether a string is strict base64 encoding of a supported image."""
    stripped = value.strip()
    if len(stripped) < 64:
        return False, ""
    try:
        raw = base64.b64decode(stripped, validate=True)
    except Exception:
        return False, ""
    if raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")) or (
        len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    ):
        return True, detect_image_mime(raw)
    return False, ""


def _coerce_to_document(item: Any) -> Document:
    """Normalize Document, Unstructured element, or raw string into a Document."""
    if isinstance(item, Document):
        return item

    if isinstance(item, str):
        is_img, mime = _looks_like_image_b64(item)
        if is_img:
            return Document(
                page_content=item.strip(),
                metadata={"modality": "image", "mime_type": mime},
            )
        return Document(page_content=item, metadata={"modality": "text"})

    meta = getattr(item, "metadata", None)
    page_num = getattr(meta, "page_number", None) if meta else None
    source = getattr(meta, "filename", "document") if meta else "document"
    item_type = type(item).__name__

    if item_type == "Table":
        html_text = getattr(meta, "text_as_html", None) if meta else None
        return Document(
            page_content=(html_text or str(item)).strip(),
            metadata={"modality": "table", "source": source, "page_number": page_num},
        )

    text = getattr(item, "text", None) or str(item)
    return Document(
        page_content=text.strip(),
        metadata={"modality": "text", "source": source, "page_number": page_num},
    )


def parse_docs(docs: list[Any]) -> dict[str, list[Document]]:
    """Group retrieved parent documents by modality (`texts`, `tables`, `images`)."""
    texts: list[Document] = []
    tables: list[Document] = []
    images: list[Document] = []

    for raw in docs:
        doc = _coerce_to_document(raw)
        modality = str(doc.metadata.get("modality", "text")).lower()
        if modality == "image":
            images.append(doc)
        elif modality == "table":
            tables.append(doc)
        else:
            texts.append(doc)

    return {"texts": texts, "tables": tables, "images": images}


def build_prompt(inputs: dict[str, Any]) -> list[BaseMessage]:
    """Construct a multimodal System + Human message list without template-brace hazards."""
    context = inputs["context"]
    question = str(inputs["question"])

    sections: list[str] = []
    for doc in context.get("texts", []):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page_number")
        page_label = f", Page {page}" if page is not None else ""
        sections.append(f"[Text | {source}{page_label}]\n{doc.page_content}")

    for doc in context.get("tables", []):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page_number")
        page_label = f", Page {page}" if page is not None else ""
        sections.append(f"[Table | {source}{page_label}]\n{doc.page_content}")

    images: list[Document] = context.get("images", [])
    if images:
        img_notes = []
        for idx, img_doc in enumerate(images, start=1):
            source = img_doc.metadata.get("source", "unknown")
            page = img_doc.metadata.get("page_number")
            page_label = f", Page {page}" if page is not None else ""
            img_notes.append(f"Image {idx}: {source}{page_label}")
        sections.append("[Attached Images]\n" + "\n".join(img_notes))

    context_block = "\n\n---\n\n".join(sections) if sections else "No relevant context found."
    text_body = f"Context:\n{context_block}\n\nQuestion: {question}"

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": text_body}]
    for img_doc in images:
        mime = img_doc.metadata.get("mime_type", "image/png")
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{img_doc.page_content}"},
            }
        )

    return [
        SystemMessage(content=_SYSTEM_INSTRUCTION),
        HumanMessage(content=content_parts),
    ]


def build_rag_chains(
    retriever: BaseRetriever,
    settings: Settings | None = None,
    *,
    text_model: BaseChatModel | None = None,
    vision_model: BaseChatModel | None = None,
) -> dict[str, Runnable[str, Any]]:
    """Build `answer_chain` and `chain_with_sources` backed by Gemini."""
    cfg = settings or load_settings()

    def _generate_answer(inputs: dict[str, Any]) -> str:
        messages = build_prompt(inputs)
        has_images = bool(inputs["context"].get("images"))
        return invoke_with_fallback(
            messages,
            cfg,
            primary_model=cfg.gemini_vision_model if has_images else cfg.gemini_text_model,
            custom_model=vision_model if has_images else text_model,
        )

    context_chain = {
        "context": retriever | RunnableLambda(parse_docs),
        "question": RunnablePassthrough(),
    }

    answer_chain = context_chain | RunnableLambda(_generate_answer)
    chain_with_sources = context_chain | RunnablePassthrough().assign(
        response=RunnableLambda(_generate_answer)
    )

    return {
        "answer_chain": answer_chain,
        "chain_with_sources": chain_with_sources,
    }
