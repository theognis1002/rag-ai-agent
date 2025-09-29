# Local RAG Agent

## Overview
This project provides a compact retrieval-augmented generation (RAG) workflow backed by a local Chroma vector store and Ollama models. It supports ingesting CSV, PDF, and TXT documents and querying them through a simple command-line interface.

## Project Layout
```
.
├── app.py                    # Console entrypoint (uses rag_app.cli)
├── src/rag_app/
│   ├── chunking.py           # Document ingestion + chunking
│   ├── config.py             # Dataclass configuration loader
│   ├── ingest.py             # Scriptable ingestion helper
│   ├── pipeline.py           # RAG pipeline orchestration
│   ├── vector_store.py       # Chroma vector store manager
│   └── cli.py                # CLI definition
├── data/
│   ├── source/               # Place CSV/PDF/TXT files here
│   └── processed/            # Reserved for generated artifacts (gitignored)
├── storage/chroma/           # Persisted Chroma database (gitignored)
├── configs/
│   └── settings.example.yaml # Optional configuration overrides
├── .gitignore
└── AGENTS.md
```

## Prerequisites
- [uv](https://github.com/astral-sh/uv) for Python dependency management
- [Ollama](https://ollama.com/) with the `llama3.2` and `mxbai-embed-large` models installed

## Setup
```bash
# Install project dependencies
uv sync

# Activate the virtual environment created by uv (optional)
source .venv/bin/activate
```

## Managing Dependencies
- Add a new dependency: `uv add <package>`
- Upgrade dependencies: `uv pip install --upgrade <package>`
- Run a module with dependencies: `uv run python -m <module>`

## Ingesting Documents
Place your source files under `data/source/`, then run:
```bash
uv run python -m rag_app.ingest
```
To ingest specific files without resetting the vector store:
```bash
uv run python app.py ingest --sources path/to/file1.pdf path/to/file2.txt --no-reset
```

Supported formats:
- CSV: each row is split into metadata + text; numeric columns are stored as metadata
- PDF: text extracted per page using `pypdf`
- TXT: UTF-8 plaintext documents

## Asking Questions
Launch the interactive chat loop:
```bash
uv run python app.py
```

Send `q` (or press `Ctrl+D`) to exit.

To run a single-shot query without the loop:
```bash
uv run python app.py ask "What do people say about the pepperoni pizza?"
```

## Configuration
Copy `configs/settings.example.yaml` to `configs/settings.yaml` to override defaults (model names, chunk size, logging level, etc.).

## Logging
Default logging is INFO. Adjust `log_level` in settings or set `UV_LOG_LEVEL` when invoking commands.