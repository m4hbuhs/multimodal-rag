# Multimodal RAG with Google Gemini

A local-first **Multimodal Retrieval-Augmented Generation (RAG)** application for understanding PDFs across **text, tables, and figures/images**, powered by **Google Gemini**, **LangChain**, **ChromaDB**, **PyMuPDF / Unstructured**, and **Streamlit**.

## What We Achieved & Impact

| Milestone | What Was Implemented | What It Helped Achieve |
| --- | --- | --- |
| **Ollama → Google Gemini Migration** | Replaced `ChatOllama` / `OllamaEmbeddings` with `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`) and `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`), plus block-safe text extraction (`extract_ai_text`). | Eliminated HTTP 400 multimodal failures from text-only local models and enabled native vision understanding of charts, diagrams, and figures. |
| **Resilient Retries & Model Fallback** | Added [`llm.py`](src/multimodal_rag/llm.py) with bounded retries, exponential backoff, and automatic model fallback (`gemini-3.5-flash-lite` → `gemini-2.5-flash` → `gemini-3.8-flash`) on transient `429`/`503`/`504` errors, plus graceful `st.error` handling in [`app.py`](app.py). | Prevented full ingestion aborts during Gemini demand spikes or quota limits and eliminated raw tracebacks in the UI. |
| **Persistent Multi-Vector Retrieval** | Replaced the broken `vectorstore.as_retriever()` setup with `MultiVectorRetriever` (`langchain-classic`), pairing persistent **ChromaDB** summaries with **LocalFileStore** parent `Document`s, deterministic UUID5 IDs, and source deduplication in [`store.py`](src/multimodal_rag/store.py). | Preserved parent texts, HTML tables, and images across restarts with zero duplicate indexing and accurate source/page citations. |
| **Cross-Platform PDF Extraction** | Built `auto` extraction in [`ingest.py`](src/multimodal_rag/ingest.py) supporting `Unstructured` (`hi_res` + Tesseract OCR) when Poppler is available and automatic `PyMuPDF` (`pymupdf`) fallback otherwise, plus image filtering, resizing, and MIME detection. | Made PDF ingestion work out of the box on Windows without requiring Poppler while keeping `hi_res` OCR support. |
| **5x Faster PDF Upload & Ingestion** | Skipped `page.find_tables()` on pages with `< 2` vector drawings (`strategy="lines"`), enabled `reasoning_effort="minimal"` for Gemini 3+ summaries, unified text/table/image summarization into one concurrent batch, merged Chroma writes into a single embedding batch, and added live `progress_callback` updates. | Cut `attention.pdf` extraction from `26.76s` to `5.57s`, completed full end-to-end ingestion in `20.79s`, and replaced frozen `0%` progress bars with real-time stage feedback. |
| **Isolated `.venv`, UI & CLI** | Isolated dependencies in a Python `3.12` `.venv` via [`pyproject.toml`](pyproject.toml), built the Streamlit chat UI ([`app.py`](app.py)) with lazy imports, and added the `multimodal-rag` CLI ([`cli.py`](src/multimodal_rag/cli.py)). | Delivered a reproducible environment, fast UI startup, and end-to-end PDF chat. |

## Architecture

```text
PDF Upload (CLI / Streamlit)
   │
   ▼
PDF Extraction (Unstructured hi_res if Poppler present, else PyMuPDF)
   ├── Text chunks     ──┐
   ├── HTML tables     ──┼──► Gemini Concurrent Summarizer (gemini-3.5-flash-lite + fallbacks)
   └── Base64 images   ──┘        │
                                  ▼
   Summaries ──► ChromaDB (gemini-embedding-001) ──┐
   Full Docs ──► LocalFileStore (docstore/)      ──┼──► MultiVectorRetriever
                                                   │
User Question ──► MultiVectorRetriever ────────────┘
                        │
                        ▼ (Top-K parent texts, tables & images)
             Brace-Safe Multimodal Prompt ──► Gemini ──► Answer + Source Citations
```

## Project Structure

```text
multimodal-rag/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── app.py                     # Streamlit PDF upload, progress & multimodal chat UI
└── src/multimodal_rag/
    ├── __init__.py            # Lazy PEP 562 package exports
    ├── config.py              # Pydantic settings (.env) & environment doctor
    ├── llm.py                 # Gemini chat builder, retry backoff & model fallback
    ├── ingest.py              # PDF extraction, image normalization & batch summarization
    ├── store.py               # Persistent ChromaDB + LocalFileStore MultiVectorRetriever
    ├── chain.py               # Modality-aware parser, prompt builder & RAG chains
    └── cli.py                 # CLI (`doctor`, `ingest`, `ask`, `chat`, `sources`, `reset`)
```

## Setup (Python 3.12 `.venv`)

1. **Create and activate the virtual environment** (Python 3.11 or 3.12):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   python -m pip install -e .
   ```

3. **Configure your Gemini API key**:

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`). Optional settings in `.env`:
   - `GEMINI_TEXT_MODEL` / `GEMINI_VISION_MODEL` (default: `gemini-3.5-flash-lite`)
   - `GEMINI_FALLBACK_MODELS` (default: `["gemini-2.5-flash","gemini-3.8-flash"]`)
   - `GEMINI_EMBED_MODEL` (default: `gemini-embedding-001`)
   - `PDF_EXTRACTOR` (`auto`, `pymupdf`, or `unstructured`)
   - `MAX_IMAGE_DIM` (`1024`), `SUMMARIZE_CONCURRENCY` (`4`), `REQUEST_TIMEOUT` (`60`)

4. **Check environment readiness**:

   ```powershell
   .\.venv\Scripts\multimodal-rag.exe doctor
   ```

   > **Note on PDF Extractors:** `PDF_EXTRACTOR=auto` uses `unstructured` (`hi_res` + Tesseract OCR) if Poppler (`pdftoppm`) is installed on `PATH`, and automatically falls back to `PyMuPDF` (`pymupdf`) otherwise.

## Usage

### Streamlit Web UI

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Upload one or more PDFs in the sidebar, click **Ingest PDFs** (live extraction, summarization, and indexing progress is shown), and ask questions in the chat panel. Expand **Retrieved sources** under any answer to inspect matching text chunks, tables, and extracted figures.

### CLI

```powershell
# Ingest a PDF
.\.venv\Scripts\multimodal-rag.exe ingest .\content\attention.pdf

# Ask a single question with sources
.\.venv\Scripts\multimodal-rag.exe ask "What is multi-head attention?" --sources

# Interactive terminal chat
.\.venv\Scripts\multimodal-rag.exe chat

# List indexed PDFs or clear the index
.\.venv\Scripts\multimodal-rag.exe sources
.\.venv\Scripts\multimodal-rag.exe reset
```
