"""Command line interface for the RAG application."""

from __future__ import annotations

import argparse
import logging
import logging.config
from typing import Iterable

from .chunking import DocumentIngestion
from .config import AppConfig, load_config
from .vector_store import VectorStoreManager
from .pipeline import RAGPipeline


LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local RAG agent CLI")
    subparsers = parser.add_subparsers(dest="command")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the knowledge base")
    ask_parser.add_argument("question", help="Question to send to the assistant")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into the vector store")
    ingest_parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="Optional paths to ingest; defaults to data/source directory",
    )
    ingest_parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not reset the vector store before ingestion",
    )

    subparsers.add_parser("info", help="Show pipeline metadata")

    return parser


def configure_logging(config: AppConfig) -> None:
    if config.logging_config_path and config.logging_config_path.exists():
        import yaml  # type: ignore

        with config.logging_config_path.open("r", encoding="utf-8") as stream:
            logging_config = yaml.safe_load(stream)
        logging.config.dictConfig(logging_config)
    else:
        logging.basicConfig(level=getattr(logging, config.log_level.upper(), logging.INFO))


def run_cli(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_config()
    configure_logging(config)

    command = getattr(args, "command", None)
    LOGGER.debug("Executing command: %s", command)

    if command == "ask":
        pipeline = RAGPipeline(config)
        response = pipeline.ask(args.question)
        print(response)  # noqa: T201 - CLI intentional stdout
        return 0

    if command == "ingest":
        ingestion = DocumentIngestion(config)
        vector_store = VectorStoreManager(config)
        sources = None
        if args.sources:
            from pathlib import Path

            sources = [Path(path) for path in args.sources]
        documents = ingestion.ingest(sources=sources)
        vector_store.refresh(documents, reset=not args.no_reset)
        LOGGER.info("Ingestion complete")
        return 0

    if command == "info":
        pipeline = RAGPipeline(config)
        metadata = pipeline.metadata()
        for key, value in metadata.items():
            print(f"{key}: {value}")  # noqa: T201 - CLI intentional stdout
        return 0

    pipeline = RAGPipeline(config)
    _run_interactive_chat(pipeline)
    return 0


def _run_interactive_chat(pipeline: RAGPipeline) -> None:
    print("\nType 'q' to quit. Ask me anything about the uploaded documents:")  # noqa: T201
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):  # pragma: no cover - user action
            print()  # noqa: T201
            break

        if question.lower() in {"q", "quit", "exit"}:
            break

        if not question:
            continue

        try:
            answer = pipeline.ask(question)
        except Exception as exc:  # pragma: no cover - runtime guard
            LOGGER.error("Failed to process question: %s", exc)
            continue

        print(f"\n{answer}")  # noqa: T201


__all__ = ["run_cli", "build_parser"]
