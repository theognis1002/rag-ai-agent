"""Document ingestion and chunking utilities."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List, Optional, Sequence
from uuid import uuid4

import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .config import AppConfig


LOGGER = logging.getLogger(__name__)


class LoaderError(Exception):
    """Raised when a loader fails irrecoverably."""


class BaseLoader(ABC):
    """Shared interface for document loaders."""

    supported_suffixes: Sequence[str] = ()

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {suffix.lower() for suffix in self.supported_suffixes}

    @abstractmethod
    def load(self, path: Path) -> List[Document]:
        """Load the given path into raw documents."""


class CSVLoader(BaseLoader):
    supported_suffixes = (".csv",)

    def load(self, path: Path) -> List[Document]:
        LOGGER.debug("Loading CSV file: %s", path)
        frame = pd.read_csv(path)
        documents: List[Document] = []

        for index, row in frame.iterrows():
            text_sections: List[str] = []
            metadata = {"source": str(path), "row": int(index)}

            for column, value in row.items():
                if pd.isna(value):
                    continue
                if isinstance(value, (int, float)):
                    metadata[column] = value
                else:
                    text_sections.append(str(value))
                    metadata.setdefault(column, str(value))

            content = "\n\n".join(text_sections).strip()
            if content:
                documents.append(Document(page_content=content, metadata=metadata))

        return documents


class PDFLoader(BaseLoader):
    supported_suffixes = (".pdf",)

    def load(self, path: Path) -> List[Document]:
        LOGGER.debug("Loading PDF file: %s", path)

        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:  # pragma: no cover - defensive guard
            raise LoaderError("pypdf package is required for PDF ingestion") from exc

        reader = PdfReader(str(path))
        documents: List[Document] = []

        for page_index, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # pragma: no cover - library specific
                LOGGER.warning("Failed to extract text from %s page %s: %s", path, page_index, exc)
                continue

            cleaned = text.strip()
            if cleaned:
                documents.append(
                    Document(
                        page_content=cleaned,
                        metadata={"source": str(path), "page": page_index},
                    )
                )

        return documents


class TextLoader(BaseLoader):
    supported_suffixes = (".txt",)

    def load(self, path: Path) -> List[Document]:
        LOGGER.debug("Loading text file: %s", path)
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            LOGGER.warning("Skipping non-UTF8 text file: %s", path)
            return []

        cleaned = content.strip()
        if not cleaned:
            return []

        return [Document(page_content=cleaned, metadata={"source": str(path)})]


class DocumentIngestion:
    """Ingests supported files and returns chunked documents ready for embedding."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        self._loaders: Sequence[BaseLoader] = (CSVLoader(), PDFLoader(), TextLoader())

    def ingest(self, sources: Optional[Iterable[Path]] = None) -> List[Document]:
        """Ingest documents from configured directory or provided sources."""

        raw_documents: List[Document] = []
        source_paths = list(sources) if sources is not None else self._discover_sources()

        LOGGER.info("Found %s source file(s) for ingestion", len(source_paths))

        for path in source_paths:
            loader = self._select_loader(path)
            if loader is None:
                LOGGER.debug("No loader for %s, skipping", path)
                continue

            try:
                documents = loader.load(path)
            except LoaderError as exc:
                LOGGER.error("Loader error for %s: %s", path, exc)
                continue
            except Exception as exc:  # pragma: no cover - defensive guard
                LOGGER.exception("Unexpected error while loading %s", path)
                continue

            LOGGER.info("Loaded %s document(s) from %s", len(documents), path)
            raw_documents.extend(documents)

        if not raw_documents:
            LOGGER.warning("No documents were ingested; returning empty list")
            return []

        chunked_documents: List[Document] = []
        for index, chunk in enumerate(self._splitter.split_documents(raw_documents)):
            metadata = dict(chunk.metadata)
            metadata.setdefault("chunk_id", uuid4().hex)
            metadata.setdefault("chunk_index", index)
            chunk.metadata = metadata
            chunked_documents.append(chunk)

        LOGGER.info("Created %s chunk(s) from %s raw document(s)", len(chunked_documents), len(raw_documents))
        return chunked_documents

    def _select_loader(self, path: Path) -> BaseLoader | None:
        for loader in self._loaders:
            if loader.supports(path):
                return loader
        return None

    def _discover_sources(self) -> List[Path]:
        if not self._config.data_source_dir.exists():
            return []
        files = [path for path in self._config.data_source_dir.rglob("*") if path.is_file()]
        files.sort()
        return files


__all__ = [
    "DocumentIngestion",
    "LoaderError",
]
