"""Vector store management utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from .config import AppConfig


LOGGER = logging.getLogger(__name__)


class VectorStoreManager:
    """Encapsulates Chroma vector store lifecycle."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._store: Optional[Chroma] = None

    @property
    def store(self) -> Chroma:
        if self._store is None:
            LOGGER.debug(
                "Initialising Chroma store at %s (collection=%s)",
                self._config.persist_directory,
                self._config.collection_name,
            )
            self._store = Chroma(
                collection_name=self._config.collection_name,
                persist_directory=str(self._config.persist_directory),
                embedding_function=OllamaEmbeddings(model=self._config.embedding_model),
            )
        return self._store

    def refresh(self, documents: Iterable[Document], reset: Optional[bool] = None) -> None:
        """Add (or replace) documents within the vector store."""

        materialised = list(documents)
        if not materialised:
            LOGGER.warning("No documents supplied for refresh; skipping vector store update")
            return

        should_reset = self._config.reset_vectorstore_on_refresh if reset is None else reset
        store = self.store

        if should_reset:
            LOGGER.info("Resetting vector store before refresh")
            store.delete_collection()
            self._store = None
            store = self.store

        LOGGER.info("Adding %s document(s) to vector store", len(materialised))
        store.add_documents(materialised)

    def retriever(self):
        """Return the retriever configured with retrieval kwargs."""

        LOGGER.debug("Creating retriever with k=%s", self._config.retrieval_k)
        return self.store.as_retriever(search_kwargs={"k": self._config.retrieval_k})

    def persist_directory(self) -> Path:
        return self._config.persist_directory

__all__ = ["VectorStoreManager"]
