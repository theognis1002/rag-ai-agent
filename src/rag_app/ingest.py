"""Standalone ingestion entrypoint."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from .chunking import DocumentIngestion
from .config import load_config
from .vector_store import VectorStoreManager


LOGGER = logging.getLogger(__name__)


def ingest(paths: Iterable[Path] | None = None, reset: bool | None = None) -> None:
    """Ingest documents into the vector store."""

    config = load_config()
    logging.basicConfig(level=getattr(logging, config.log_level.upper(), logging.INFO))

    ingestion = DocumentIngestion(config)
    vector_store = VectorStoreManager(config)
    documents = ingestion.ingest(sources=list(paths) if paths is not None else None)
    vector_store.refresh(documents, reset=reset)
    LOGGER.info("Ingestion workflow completed")


if __name__ == "__main__":
    ingest()
