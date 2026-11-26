"""Streamlit web UI for Multimodal PDF RAG powered by Google Gemini."""

from __future__ import annotations

import base64
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import streamlit as st

import multimodal_rag.config as rag_config

st.set_page_config(
    page_title="Multimodal PDF Chat",
    page_icon=":material/description:",
    layout="wide",
)

SUGGESTIONS = {
    ":blue[:material/summarize:] Summarize key findings": (
        "Summarize the main contributions and findings across the indexed documents."
    ),
    ":green[:material/table_chart:] Explain tables & metrics": (
        "What tables or benchmark metrics appear in the documents and what do they show?"
    ),
    ":orange[:material/image:] Describe figures & diagrams": (
        "Describe the key architecture diagrams or figures in the documents."
    ),
}


class _SimpleHTMLTableParser(HTMLParser):
    """Parse flat HTML <table> rows into Python lists for native st.table display."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_row = False
        self._in_cell = False
        self._has_spans = False
        self._current_row: list[str] = []
        self._current_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        attr_dict = dict(attrs)
        if "colspan" in attr_dict or "rowspan" in attr_dict:
            self._has_spans = True
        if lower == "tr":
            self._in_row = True
            self._current_row = []
        elif lower in ("th", "td") and self._in_row:
            self._in_cell = True
            self._current_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in ("th", "td") and self._in_cell:
            self._current_row.append("".join(self._current_cell).strip())
            self._in_cell = False
        elif lower == "tr" and self._in_row:
            if self._current_row:
                self.rows.append(self._current_row)
            self._in_row = False


def _render_table_content(table_html_or_text: str) -> None:
    if "<table" not in table_html_or_text.lower():
        st.text(table_html_or_text)
        return
    parser = _SimpleHTMLTableParser()
    parser.feed(table_html_or_text)
    if parser.rows and not parser._has_spans and len({len(r) for r in parser.rows}) == 1:
        headers, *body = parser.rows
        if body:
            records = [dict(zip(headers, row, strict=False)) for row in body]
            st.dataframe(records, width="stretch", hide_index=True)
            return
    st.html(table_html_or_text)


def _render_sources(context: dict[str, Any]) -> None:
    texts = context.get("texts", [])
    tables = context.get("tables", [])
    images = context.get("images", [])
    total = len(texts) + len(tables) + len(images)
    if total == 0:
        return

    with st.expander(
        f"Retrieved sources ({len(texts)} text, {len(tables)} tables, {len(images)} images)"
    ):
        for doc in texts:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page_number")
            st.caption(f"Text — {src}" + (f", page {page}" if page is not None else ""))
            st.markdown(doc.page_content)
            st.divider()

        for doc in tables:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page_number")
            st.caption(f"Table — {src}" + (f", page {page}" if page is not None else ""))
            _render_table_content(doc.page_content)
            st.divider()

        for idx, doc in enumerate(images, start=1):
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page_number")
            caption = f"Figure {idx} — {src}" + (f", page {page}" if page is not None else "")
            try:
                img_bytes = base64.b64decode(doc.page_content)
                st.image(
                    img_bytes,
                    caption=caption,
                    alt=f"Retrieved figure {idx} from {src}",
                    width="content",
                )
            except Exception:
                st.caption(f"{caption} (preview unavailable)")


@st.cache_resource(max_entries=4)
def _get_store(
    api_key: str,
    embed_model: str,
    chroma_dir: str,
    docstore_dir: str,
    collection_name: str,
):
    import multimodal_rag.store as rag_store

    cfg = rag_config.load_settings(
        google_api_key=api_key,
        gemini_embed_model=embed_model,
        chroma_dir=Path(chroma_dir),
        docstore_dir=Path(docstore_dir),
        collection_name=collection_name,
    )
    return rag_store.MultiModalStore(cfg)


st.session_state.setdefault("messages", [])
base_settings = rag_config.load_settings()

with st.sidebar:
    st.header("Configuration")

    api_key_override = st.text_input(
        "Gemini API key",
        value=base_settings.google_api_key or "",
        type="password",
        key="api_key_input",
        help="Loaded from .env if present, or paste a key for this session.",
    )
    effective_key = api_key_override.strip() or base_settings.google_api_key

    if effective_key:
        st.success("Gemini API key configured.", icon=":material/check_circle:")
    else:
        st.warning(
            "Set `GOOGLE_API_KEY` in `.env` or paste your key above to ingest and chat.",
            title="API key required",
        )

    text_model = st.text_input(
        "Text & reasoning model",
        value=base_settings.gemini_text_model,
        key="text_model_input",
    )
    vision_model = st.text_input(
        "Vision model",
        value=base_settings.gemini_vision_model,
        key="vision_model_input",
    )
    embed_model = st.text_input(
        "Embedding model",
        value=base_settings.gemini_embed_model,
        key="embed_model_input",
    )
    if base_settings.gemini_fallback_models:
        st.caption(
            f"Auto-fallbacks on 429/503: {', '.join(base_settings.gemini_fallback_models)}"
        )
    extractor = st.segmented_control(
        "PDF extractor",
        options=["auto", "pymupdf", "unstructured"],
        default=base_settings.pdf_extractor,
        key="extractor_control",
    )
    retrieval_k = st.slider(
        "Retrieved chunks (k)",
        min_value=1,
        max_value=10,
        value=base_settings.retrieval_k,
        key="retrieval_k_slider",
    )

    st.divider()
    st.subheader("PDF ingestion")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    store: Any = None
    if effective_key:
        store = _get_store(
            effective_key,
            embed_model,
            str(base_settings.chroma_dir),
            str(base_settings.docstore_dir),
            base_settings.collection_name,
        )

    if st.button(
        "Ingest PDFs",
        icon=":material/upload_file:",
        type="primary",
        width="stretch",
        disabled=not (effective_key and uploaded_files),
        key="ingest_btn",
    ):
        import multimodal_rag.ingest as rag_ingest

        assert store is not None
        active_settings = rag_config.load_settings(
            google_api_key=effective_key,
            gemini_text_model=text_model,
            gemini_vision_model=vision_model,
            gemini_embed_model=embed_model,
            pdf_extractor=extractor or "auto",
            retrieval_k=retrieval_k,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            progress = st.progress(0, text="Starting PDF ingestion...")
            total_files = len(uploaded_files)
            try:
                for idx, uploaded in enumerate(uploaded_files, start=1):
                    target = Path(tmpdir) / uploaded.name
                    target.write_bytes(uploaded.getvalue())

                    def _on_progress(
                        msg: str,
                        frac: float,
                        file_idx: int = idx,
                    ) -> None:
                        overall = ((file_idx - 1) + frac) / total_files
                        progress.progress(
                            min(max(overall, 0.0), 1.0),
                            text=f"[{file_idx}/{total_files}] {msg}",
                        )

                    result = rag_ingest.ingest_pdf(
                        target,
                        settings=active_settings,
                        store=store,
                        replace_existing=True,
                        progress_callback=_on_progress,
                    )
                    st.toast(
                        f"Indexed {result.source} in {result.elapsed_seconds}s: "
                        f"{result.text_count} text, {result.table_count} tables, "
                        f"{result.image_count} images",
                        icon=":material/check_circle:",
                    )
            except Exception as exc:
                progress.empty()
                st.error(
                    f"Could not ingest PDFs: {exc}",
                    title="Ingestion failed",
                )

    st.divider()
    st.subheader("Indexed documents")
    if store is not None:
        sources = store.list_sources()
        if sources:
            st.dataframe(sources, width="stretch", hide_index=True)
            if st.button(
                "Clear index",
                icon=":material/delete:",
                width="stretch",
                key="reset_btn",
            ):
                store.clear()
                st.session_state.messages = []
                st.rerun()
        else:
            st.caption("No PDFs indexed yet.")
    else:
        st.caption("Configure a Gemini API key to inspect the vector store.")


st.title("Multimodal PDF Chat")
st.caption(
    "Ask questions across extracted text, tables, and figures using Google Gemini and ChromaDB."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("context"):
            _render_sources(msg["context"])

prompt = st.chat_input(
    "Ask a question about your PDFs",
    submit_mode="disable",
    key="chat_input",
)

if not st.session_state.messages:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try asking:",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="suggestion_pills",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not effective_key or store is None:
            reply = "Please configure your Gemini API key in the sidebar or `.env` first."
            st.warning(reply, title="Missing API key")
            st.session_state.messages.append({"role": "assistant", "content": reply})
        elif not store.list_sources():
            reply = "No PDFs are indexed yet. Upload and ingest at least one PDF in the sidebar."
            st.info(reply, title="Index is empty")
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            active_settings = rag_config.load_settings(
                google_api_key=effective_key,
                gemini_text_model=text_model,
                gemini_vision_model=vision_model,
                gemini_embed_model=embed_model,
                retrieval_k=retrieval_k,
            )
            try:
                with st.status(
                    ":shimmer[Searching multimodal context and generating response]",
                    type="compact",
                ) as status:
                    import multimodal_rag.chain as rag_chain

                    retriever = store.as_retriever(k=retrieval_k)
                    chains = rag_chain.build_rag_chains(retriever, active_settings)
                    result = chains["chain_with_sources"].invoke(prompt)
                    status.update(label="Retrieved multimodal context", state="complete")

                answer = result["response"]
                context = result["context"]
                st.markdown(answer)
                _render_sources(context)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "context": context,
                    }
                )
            except Exception as exc:
                st.error(
                    f"Failed to answer question: {exc}",
                    title="Query failed",
                )
