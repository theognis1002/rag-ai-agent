"""Simple RAG pipeline orchestration."""

from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from .config import AppConfig
from .vector_store import VectorStoreManager


LOGGER = logging.getLogger(__name__)


class RAGPipeline:
    """Minimal retrieval-augmented generation interface."""

    def __init__(self, config: AppConfig, vector_store: VectorStoreManager | None = None) -> None:
        self._config = config
        self._vector_store = vector_store or VectorStoreManager(config)
        self._prompt = ChatPromptTemplate.from_template(
            """
            You are an expert assistant answering questions about a pizza restaurant.

            Relevant reviews:
            {reviews}

            Question: {question}
            """
        )
        self._model = OllamaLLM(model=config.llm_model)

    def ask(self, question: str) -> str:
        """Answer a user question using retrieval + LLM."""

        sanitized = question.strip()
        if not sanitized:
            raise ValueError("Question cannot be empty")

        LOGGER.info("Processing question: %s", sanitized)
        retriever = self._vector_store.retriever()
        reviews = retriever.invoke(sanitized)

        LOGGER.debug("Retrieved %s review chunk(s)", len(reviews))

        chain = self._prompt | self._model
        response = chain.invoke({"reviews": reviews, "question": sanitized})
        return str(response)

    def raw_retriever(self):
        return self._vector_store.retriever()

    def metadata(self) -> Dict[str, Any]:
        """Return pipeline configuration metadata."""

        return {
            "model": self._config.llm_model,
            "embedding_model": self._config.embedding_model,
            "collection": self._config.collection_name,
            "persist_directory": str(self._config.persist_directory),
        }


__all__ = ["RAGPipeline"]
