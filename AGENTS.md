# Agent Collaboration Guide

## Workflow
- Run `uv sync` to install dependencies before development.
- Ingest documents with `uv run python -m rag_app.ingest` after adding new files under `data/source/`.
- Use `uv run python app.py ask "question"` to query the assistant.

## Logging
- Leave default INFO level unless troubleshooting; adjust via `configs/settings.yaml` if needed.
- Avoid adding `print` statements in shared code.

## Data Management
- Place raw documents in `data/source/`; avoid committing processed data or vector indices.
- If deleting documents, re-run ingestion to keep embeddings aligned.

## Code Style
- Keep classes compact and focused; extend existing modules rather than introducing new patterns.
- Prefer dependency injection for new services to keep the pipeline testable.
