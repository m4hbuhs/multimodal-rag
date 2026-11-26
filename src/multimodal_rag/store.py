"""Persistent ChromaDB + LocalFileStore backed MultiVectorRetriever."""

from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever, SearchType
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from multimodal_rag.config import Settings, load_settings
from multimodal_rag.ingest import ExtractedElements


def _stable_doc_id(source: str, modality: str, index: int, content: str) -> str:
    """Create a deterministic UUID5 from source, modality, index, and content hash."""
    digest = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{modality}:{index}:{digest}"))


class MultiModalStore:
    """Manages summary vector embeddings (Chroma) and parent documents (LocalFileStore)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.id_key = "doc_id"

        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.settings.docstore_dir.mkdir(parents=True, exist_ok=True)

        self.embeddings = embeddings or GoogleGenerativeAIEmbeddings(
            model=self.settings.gemini_embed_model,
            google_api_key=self.settings.require_api_key(),
        )
        self.vectorstore = Chroma(
            collection_name=self.settings.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.settings.chroma_dir),
        )
        self.byte_store = LocalFileStore(str(self.settings.docstore_dir))
        self.retriever = MultiVectorRetriever(
            vectorstore=self.vectorstore,
            byte_store=self.byte_store,
            id_key=self.id_key,
            search_type=SearchType.similarity,
            search_kwargs={"k": self.settings.retrieval_k},
        )

    def as_retriever(self, k: int | None = None) -> MultiVectorRetriever:
        """Return a MultiVectorRetriever configured with optional custom `k`."""
        top_k = k if k is not None else self.settings.retrieval_k
        return MultiVectorRetriever(
            vectorstore=self.vectorstore,
            docstore=self.retriever.docstore,
            id_key=self.id_key,
            search_type=SearchType.similarity,
            search_kwargs={"k": top_k},
        )

    def _prepare_modality_batch(
        self,
        parents: list[Document],
        summaries: list[str],
        modality: str,
    ) -> tuple[list[Document], list[tuple[str, Document]]]:
        if not parents:
            return [], []
        if len(parents) != len(summaries):
            raise ValueError(
                f"Mismatched {modality} count: {len(parents)} docs vs {len(summaries)} summaries."
            )

        summary_docs: list[Document] = []
        parent_pairs: list[tuple[str, Document]] = []

        for idx, (parent, summary) in enumerate(zip(parents, summaries, strict=True)):
            clean_summary = summary.strip() or parent.page_content[:500]
            source = str(parent.metadata.get("source", "unknown"))
            doc_id = _stable_doc_id(source, modality, idx, parent.page_content)

            parent_meta = {**parent.metadata, "modality": modality, self.id_key: doc_id}
            parent_doc = Document(page_content=parent.page_content, metadata=parent_meta)

            summary_meta = {
                self.id_key: doc_id,
                "modality": modality,
                "source": source,
                "page_number": parent.metadata.get("page_number"),
            }
            summary_docs.append(Document(page_content=clean_summary, metadata=summary_meta))
            parent_pairs.append((doc_id, parent_doc))

        return summary_docs, parent_pairs

    def add_elements(
        self,
        elements: ExtractedElements,
        *,
        text_summaries: list[str],
        table_summaries: list[str],
        image_summaries: list[str],
    ) -> int:
        """Index text, table, and image summaries in one batch while storing parents."""
        all_summaries: list[Document] = []
        all_parents: list[tuple[str, Document]] = []

        for parents, summaries, modality in (
            (elements.texts, text_summaries, "text"),
            (elements.tables, table_summaries, "table"),
            (elements.images, image_summaries, "image"),
        ):
            s_docs, p_pairs = self._prepare_modality_batch(parents, summaries, modality)
            all_summaries.extend(s_docs)
            all_parents.extend(p_pairs)

        if not all_summaries:
            return 0

        self.vectorstore.add_documents(all_summaries, ids=[p[0] for p in all_parents])
        self.retriever.docstore.mset(all_parents)
        return len(all_parents)

    def list_sources(self) -> list[dict[str, Any]]:
        """Summarize indexed documents grouped by PDF source filename."""
        result = self.vectorstore.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        grouped: dict[str, dict[str, int]] = defaultdict(
            lambda: {"text": 0, "table": 0, "image": 0, "total": 0}
        )
        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            modality = str(meta.get("modality", "text"))
            if modality not in ("text", "table", "image"):
                modality = "text"
            grouped[source][modality] += 1
            grouped[source]["total"] += 1

        return [
            {"source": source, **counts}
            for source, counts in sorted(grouped.items())
        ]

    def delete_source(self, source: str) -> int:
        """Delete all vectors and docstore entries belonging to `source`."""
        result = self.vectorstore.get(where={"source": source}, include=["metadatas"])
        ids = result.get("ids") or []
        if not ids:
            return 0
        metadatas = result.get("metadatas") or []
        doc_ids = [
            str(m[self.id_key])
            for m in metadatas
            if m and self.id_key in m
        ]
        self.vectorstore.delete(ids=ids)
        if doc_ids:
            self.retriever.docstore.mdelete(doc_ids)
        return len(ids)

    def clear(self) -> None:
        """Delete all entries in the Chroma collection and local docstore."""
        result = self.vectorstore.get(include=[])
        ids = result.get("ids") or []
        if ids:
            self.vectorstore.delete(ids=ids)
        for item in Path(self.settings.docstore_dir).iterdir():
            if item.is_file():
                item.unlink()
