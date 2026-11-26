"""PDF extraction, image normalization, and Gemini-powered summarization."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image as PILImage

from multimodal_rag.config import Settings, find_poppler, find_tesseract, load_settings
from multimodal_rag.llm import batch_with_fallback, extract_ai_text

if TYPE_CHECKING:
    from multimodal_rag.store import MultiModalStore

logger = logging.getLogger(__name__)

_TEXT_SUMMARY_PROMPT = (
    "You are an assistant tasked with summarizing tables and text from technical documents.\n"
    "Give a concise, factual summary that preserves key terms, numbers, entities, and concepts.\n"
    "Respond only with the summary and no preamble.\n\n"
    "Content:\n{element}"
)

_IMAGE_SUMMARY_PROMPT = (
    "Describe this image in detail so it can be retrieved accurately for document Q&A. "
    "Include diagram structure, component names, axis labels, trends, numeric values, "
    "and any visible text."
)


@dataclass
class ExtractedElements:
    """Normalized parent documents separated by modality."""

    source: str
    extractor_used: str
    texts: list[Document] = field(default_factory=list)
    tables: list[Document] = field(default_factory=list)
    images: list[Document] = field(default_factory=list)


@dataclass
class IngestionResult:
    """Summary statistics produced by an end-to-end PDF ingestion run."""

    source: str
    extractor_used: str
    text_count: int
    table_count: int
    image_count: int
    elapsed_seconds: float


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


def detect_image_mime(raw_bytes: bytes) -> str:
    """Detect common raster image MIME types from magic bytes."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def normalize_image(
    data: str | bytes,
    *,
    max_dim: int = 1536,
    min_bytes: int = 1024,
    min_side: int = 32,
) -> tuple[str, str] | None:
    """Validate, filter tiny artifacts, resize oversized images, and return (b64, mime)."""
    if isinstance(data, str):
        raw_str = data.split(",", 1)[1] if data.startswith("data:") and "," in data else data
        try:
            raw_bytes = base64.b64decode(raw_str, validate=True)
        except Exception:
            return None
    else:
        raw_bytes = data

    if len(raw_bytes) < min_bytes:
        return None

    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width < min_side or height < min_side:
                return None

            orig_format = (img.format or "").upper()
            needs_resize = max(width, height) > max_dim
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )

            if not needs_resize and orig_format in ("JPEG", "PNG", "WEBP"):
                mime = f"image/{orig_format.lower()}"
                return base64.b64encode(raw_bytes).decode("ascii"), mime

            working = img.copy()
            if needs_resize:
                working.thumbnail((max_dim, max_dim), PILImage.Resampling.LANCZOS)

            buf = io.BytesIO()
            if has_alpha or orig_format == "PNG":
                if working.mode not in ("RGB", "RGBA"):
                    working = working.convert("RGBA" if has_alpha else "RGB")
                working.save(buf, format="PNG")
                mime = "image/png"
            else:
                if working.mode != "RGB":
                    working = working.convert("RGB")
                working.save(buf, format="JPEG", quality=85)
                mime = "image/jpeg"
            return base64.b64encode(buf.getvalue()).decode("ascii"), mime
    except Exception:
        return None


def _rows_to_html(rows: list[list[Any]]) -> str:
    """Convert extracted table cell rows into clean semantic HTML."""
    lines = ["<table>"]
    for r_idx, row in enumerate(rows):
        tag = "th" if r_idx == 0 else "td"
        cells = "".join(
            f"<{tag}>{html.escape(str(cell or '').strip())}</{tag}>" for cell in row
        )
        lines.append(f"  <tr>{cells}</tr>")
    lines.append("</table>")
    return "\n".join(lines)


def _extract_with_unstructured(pdf_path: Path, settings: Settings) -> ExtractedElements:
    """Extract texts, tables, and images using Unstructured's hi_res pipeline."""
    tesseract = find_tesseract(settings.tesseract_cmd)
    if tesseract:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tesseract

    poppler_dir = find_poppler(settings.poppler_path)
    original_path = os.environ.get("PATH", "")
    if poppler_dir and poppler_dir not in original_path:
        os.environ["PATH"] = f"{poppler_dir}{os.pathsep}{original_path}"

    try:
        from unstructured.partition.pdf import partition_pdf

        chunks = partition_pdf(
            filename=str(pdf_path),
            infer_table_structure=True,
            strategy="hi_res",
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
            chunking_strategy="by_title",
            max_characters=settings.max_chunk_chars,
            combine_text_under_n_chars=settings.combine_text_under_n_chars,
            new_after_n_chars=settings.new_after_n_chars,
        )
    finally:
        os.environ["PATH"] = original_path

    source = pdf_path.name
    texts: list[Document] = []
    tables: list[Document] = []
    images: list[Document] = []
    seen_img_hashes: set[str] = set()

    def _maybe_add_image(b64_payload: str | None, page_number: int | None) -> None:
        if not b64_payload:
            return
        normalized = normalize_image(
            b64_payload,
            max_dim=settings.max_image_dim,
            min_bytes=settings.min_image_bytes,
        )
        if not normalized:
            return
        clean_b64, mime = normalized
        digest = hashlib.sha256(clean_b64.encode("ascii")).hexdigest()
        if digest in seen_img_hashes:
            return
        seen_img_hashes.add(digest)
        images.append(
            Document(
                page_content=clean_b64,
                metadata={
                    "modality": "image",
                    "source": source,
                    "page_number": page_number,
                    "mime_type": mime,
                    "image_index": len(images),
                },
            )
        )

    for chunk in chunks:
        chunk_type = type(chunk).__name__
        meta = getattr(chunk, "metadata", None)
        page_num = getattr(meta, "page_number", None) if meta else None

        if chunk_type == "Table":
            table_html = getattr(meta, "text_as_html", None) if meta else None
            content = (table_html or str(chunk)).strip()
            if content:
                tables.append(
                    Document(
                        page_content=content,
                        metadata={
                            "modality": "table",
                            "source": source,
                            "page_number": page_num,
                            "table_index": len(tables),
                        },
                    )
                )
        elif chunk_type == "Image":
            b64_payload = getattr(meta, "image_base64", None) if meta else None
            _maybe_add_image(b64_payload, page_num)
        elif chunk_type == "CompositeElement":
            content = str(chunk).strip()
            if content:
                texts.append(
                    Document(
                        page_content=content,
                        metadata={
                            "modality": "text",
                            "source": source,
                            "page_number": page_num,
                            "chunk_index": len(texts),
                        },
                    )
                )
            orig_elements = getattr(meta, "orig_elements", None) or []
            for el in orig_elements:
                if type(el).__name__ == "Image":
                    el_meta = getattr(el, "metadata", None)
                    el_b64 = getattr(el_meta, "image_base64", None) if el_meta else None
                    el_page = getattr(el_meta, "page_number", page_num) if el_meta else page_num
                    _maybe_add_image(el_b64, el_page)

    return ExtractedElements(
        source=source,
        extractor_used="unstructured",
        texts=texts,
        tables=tables,
        images=images,
    )


def _extract_with_pymupdf(pdf_path: Path, settings: Settings) -> ExtractedElements:
    """Extract texts, tables, and embedded images via PyMuPDF without requiring Poppler."""
    import pymupdf

    source = pdf_path.name
    texts: list[Document] = []
    tables: list[Document] = []
    images: list[Document] = []
    seen_xrefs: set[int] = set()
    seen_hashes: set[str] = set()

    buffer_parts: list[str] = []
    buffer_start_page: int | None = None

    def _flush_text_buffer() -> None:
        nonlocal buffer_parts, buffer_start_page
        combined = "\n\n".join(buffer_parts).strip()
        if combined:
            texts.append(
                Document(
                    page_content=combined,
                    metadata={
                        "modality": "text",
                        "source": source,
                        "page_number": buffer_start_page,
                        "chunk_index": len(texts),
                    },
                )
            )
        buffer_parts = []
        buffer_start_page = None

    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1

            # Extract structured tables only on pages with vector line drawings
            if hasattr(page, "find_tables"):
                try:
                    if len(page.get_drawings()) >= 2:
                        found_tables = page.find_tables(strategy="lines")
                        for tbl in getattr(found_tables, "tables", []):
                            rows = tbl.extract()
                            if rows:
                                tables.append(
                                    Document(
                                        page_content=_rows_to_html(rows),
                                        metadata={
                                            "modality": "table",
                                            "source": source,
                                            "page_number": page_num,
                                            "table_index": len(tables),
                                        },
                                    )
                                )
                except Exception as exc:
                    logger.debug("Table detection skipped on page %s: %s", page_num, exc)

            # Extract embedded raster images
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                raw_bytes = extracted.get("image")
                if not raw_bytes:
                    continue
                normalized = normalize_image(
                    raw_bytes,
                    max_dim=settings.max_image_dim,
                    min_bytes=settings.min_image_bytes,
                )
                if not normalized:
                    continue
                clean_b64, mime = normalized
                digest = hashlib.sha256(clean_b64.encode("ascii")).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                images.append(
                    Document(
                        page_content=clean_b64,
                        metadata={
                            "modality": "image",
                            "source": source,
                            "page_number": page_num,
                            "mime_type": mime,
                            "image_index": len(images),
                        },
                    )
                )

            # Extract page text and group into chunks up to max_chunk_chars
            page_text = page.get_text("text").strip()
            if page_text:
                current_len = sum(len(p) for p in buffer_parts)
                if buffer_parts and current_len + len(page_text) > settings.max_chunk_chars:
                    _flush_text_buffer()
                if buffer_start_page is None:
                    buffer_start_page = page_num
                buffer_parts.append(page_text)
                if sum(len(p) for p in buffer_parts) >= settings.new_after_n_chars:
                    _flush_text_buffer()

    _flush_text_buffer()

    return ExtractedElements(
        source=source,
        extractor_used="pymupdf",
        texts=texts,
        tables=tables,
        images=images,
    )


def extract_pdf_elements(
    pdf_path: str | Path,
    settings: Settings | None = None,
) -> ExtractedElements:
    """Extract normalized text, table, and image documents from a PDF file."""
    cfg = settings or load_settings()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    mode = cfg.pdf_extractor
    if mode == "pymupdf":
        return _extract_with_pymupdf(path, cfg)

    if mode == "unstructured":
        return _extract_with_unstructured(path, cfg)

    # Auto mode: prefer Unstructured hi_res when Poppler is available, else PyMuPDF
    if find_poppler(cfg.poppler_path):
        try:
            return _extract_with_unstructured(path, cfg)
        except Exception as exc:
            logger.warning(
                "Unstructured extraction failed (%s); falling back to PyMuPDF.", exc
            )
    else:
        logger.info("Poppler (pdftoppm) not found; using PyMuPDF extractor.")

    return _extract_with_pymupdf(path, cfg)


def _text_summary_messages(doc: Document) -> list[HumanMessage]:
    return [HumanMessage(content=_TEXT_SUMMARY_PROMPT.format(element=doc.page_content))]


def _image_summary_messages(doc: Document) -> list[HumanMessage]:
    mime = doc.metadata.get("mime_type", "image/png")
    return [
        HumanMessage(
            content=[
                {"type": "text", "text": _IMAGE_SUMMARY_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{doc.page_content}"},
                },
            ]
        )
    ]


def summarize_texts_or_tables(
    docs: list[Document],
    settings: Settings,
    *,
    chat_model: BaseChatModel | None = None,
) -> list[str]:
    """Summarize text or HTML table documents using Gemini with retry and fallback."""
    if not docs:
        return []
    messages_batch = [_text_summary_messages(doc) for doc in docs]
    return batch_with_fallback(
        messages_batch,
        settings,
        primary_model=settings.gemini_text_model,
        custom_model=chat_model,
        reasoning_effort="minimal",
    )


def summarize_images(
    image_docs: list[Document],
    settings: Settings,
    *,
    vision_model: BaseChatModel | None = None,
) -> list[str]:
    """Generate retrieval-oriented descriptions of extracted images using Gemini Vision."""
    if not image_docs:
        return []
    messages_batch = [_image_summary_messages(doc) for doc in image_docs]
    return batch_with_fallback(
        messages_batch,
        settings,
        primary_model=settings.gemini_vision_model,
        custom_model=vision_model,
        reasoning_effort="minimal",
    )


def ingest_pdf(
    pdf_path: str | Path,
    *,
    settings: Settings | None = None,
    store: MultiModalStore | None = None,
    text_model: BaseChatModel | None = None,
    vision_model: BaseChatModel | None = None,
    replace_existing: bool = True,
    progress_callback: Any | None = None,
) -> IngestionResult:
    """Run full PDF extraction, multimodal Gemini summarization, and indexing."""
    from multimodal_rag.store import MultiModalStore

    cfg = settings or load_settings()
    active_store = store or MultiModalStore(cfg)

    def _notify(message: str, fraction: float) -> None:
        if progress_callback is not None:
            progress_callback(message, fraction)

    start = time.perf_counter()
    _notify(f"Extracting text, tables, and images from {Path(pdf_path).name}...", 0.1)
    elements = extract_pdf_elements(pdf_path, cfg)

    n_text, n_table, n_img = len(elements.texts), len(elements.tables), len(elements.images)
    _notify(
        f"Summarizing {n_text} text chunks, {n_table} tables, {n_img} images with Gemini...",
        0.3,
    )

    if (
        text_model is None
        and vision_model is None
        and cfg.gemini_text_model == cfg.gemini_vision_model
    ):
        combined_msgs = (
            [_text_summary_messages(d) for d in elements.texts]
            + [_text_summary_messages(d) for d in elements.tables]
            + [_image_summary_messages(d) for d in elements.images]
        )
        all_summaries = batch_with_fallback(
            combined_msgs,
            cfg,
            primary_model=cfg.gemini_text_model,
            reasoning_effort="minimal",
        )
        text_summaries = all_summaries[:n_text]
        table_summaries = all_summaries[n_text : n_text + n_table]
        image_summaries = all_summaries[n_text + n_table :]
    else:
        text_summaries = summarize_texts_or_tables(
            elements.texts, cfg, chat_model=text_model
        )
        table_summaries = summarize_texts_or_tables(
            elements.tables, cfg, chat_model=text_model
        )
        image_summaries = summarize_images(
            elements.images, cfg, vision_model=vision_model
        )

    _notify("Generating embeddings & saving to ChromaDB...", 0.8)
    if replace_existing:
        active_store.delete_source(elements.source)

    active_store.add_elements(
        elements,
        text_summaries=text_summaries,
        table_summaries=table_summaries,
        image_summaries=image_summaries,
    )
    elapsed = time.perf_counter() - start
    _notify(f"Indexed {elements.source} in {elapsed:.1f}s", 1.0)

    return IngestionResult(
        source=elements.source,
        extractor_used=elements.extractor_used,
        text_count=len(elements.texts),
        table_count=len(elements.tables),
        image_count=len(elements.images),
        elapsed_seconds=round(elapsed, 2),
    )
