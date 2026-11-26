"""Command-line interface for Multimodal RAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from multimodal_rag.chain import build_rag_chains
from multimodal_rag.config import load_settings, run_doctor
from multimodal_rag.ingest import ingest_pdf
from multimodal_rag.store import MultiModalStore


def _cmd_doctor() -> int:
    report = run_doctor(load_settings())
    print(json.dumps(report, indent=2))
    return 0 if report["api_key_configured"] else 1


def _cmd_ingest(pdf_paths: list[str], replace: bool) -> int:
    settings = load_settings()
    store = MultiModalStore(settings)
    for raw_path in pdf_paths:
        path = Path(raw_path)
        print(f"Ingesting {path} ...")
        result = ingest_pdf(path, settings=settings, store=store, replace_existing=replace)
        print(
            f"Done ({result.extractor_used}, {result.elapsed_seconds}s): "
            f"{result.text_count} text chunks, {result.table_count} tables, "
            f"{result.image_count} images."
        )
    return 0


def _print_sources(context: dict) -> None:
    print("\n--- Sources ---")
    for doc in context.get("texts", []):
        print(
            f"[Text] {doc.metadata.get('source')} (page {doc.metadata.get('page_number')})"
        )
    for doc in context.get("tables", []):
        print(
            f"[Table] {doc.metadata.get('source')} (page {doc.metadata.get('page_number')})"
        )
    for doc in context.get("images", []):
        print(
            f"[Image] {doc.metadata.get('source')} (page {doc.metadata.get('page_number')}, "
            f"{doc.metadata.get('mime_type', 'image/png')})"
        )


def _cmd_ask(question: str, k: int | None, show_sources: bool) -> int:
    settings = load_settings()
    store = MultiModalStore(settings)
    retriever = store.as_retriever(k=k)
    chains = build_rag_chains(retriever, settings)
    result = chains["chain_with_sources"].invoke(question)
    print(result["response"])
    if show_sources:
        _print_sources(result["context"])
    return 0


def _cmd_chat(k: int | None) -> int:
    settings = load_settings()
    store = MultiModalStore(settings)
    retriever = store.as_retriever(k=k)
    chains = build_rag_chains(retriever, settings)

    print("Multimodal RAG chat (Gemini). Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            break
        result = chains["chain_with_sources"].invoke(question)
        print(f"\nAssistant: {result['response']}")
        _print_sources(result["context"])
    return 0


def _cmd_sources() -> int:
    store = MultiModalStore(load_settings())
    sources = store.list_sources()
    if not sources:
        print("No documents indexed yet.")
    else:
        print(json.dumps(sources, indent=2))
    return 0


def _cmd_reset() -> int:
    store = MultiModalStore(load_settings())
    store.clear()
    print("Cleared ChromaDB vectors and local docstore.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multimodal-rag",
        description="Multimodal RAG CLI powered by Google Gemini.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python venv, API key, and PDF tools.")

    ingest_p = sub.add_parser("ingest", help="Extract, summarize, and index PDF files.")
    ingest_p.add_argument("pdfs", nargs="+", help="One or more PDF paths to ingest.")
    ingest_p.add_argument(
        "--no-replace",
        action="store_true",
        help="Keep existing chunks for the same filename instead of replacing.",
    )

    ask_p = sub.add_parser("ask", help="Ask a single question against indexed PDFs.")
    ask_p.add_argument("question", help="Question to ask.")
    ask_p.add_argument("-k", type=int, default=None, help="Number of chunks to retrieve.")
    ask_p.add_argument("--sources", action="store_true", help="Print retrieved sources.")

    chat_p = sub.add_parser("chat", help="Start an interactive Q&A session.")
    chat_p.add_argument("-k", type=int, default=None, help="Number of chunks to retrieve.")

    sub.add_parser("sources", help="List indexed PDFs and chunk counts.")
    sub.add_parser("reset", help="Clear all indexed vectors and stored parent documents.")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "ingest":
        return _cmd_ingest(args.pdfs, replace=not args.no_replace)
    if args.command == "ask":
        return _cmd_ask(args.question, k=args.k, show_sources=args.sources)
    if args.command == "chat":
        return _cmd_chat(k=args.k)
    if args.command == "sources":
        return _cmd_sources()
    if args.command == "reset":
        return _cmd_reset()
    return 1


if __name__ == "__main__":
    sys.exit(main())
