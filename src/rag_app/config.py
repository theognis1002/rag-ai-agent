"""Application configuration utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_SETTINGS_PATH = Path("configs/settings.yaml")
DEFAULT_LOGGING_PATH = Path("configs/logging.yaml")


@dataclass(slots=True)
class AppConfig:
    """Runtime configuration for the RAG application."""

    data_source_dir: Path = field(default_factory=lambda: Path("data/source"))
    data_processed_dir: Path = field(default_factory=lambda: Path("data/processed"))
    persist_directory: Path = field(default_factory=lambda: Path("storage/chroma"))
    collection_name: str = "restaurant_reviews"
    embedding_model: str = "mxbai-embed-large"
    llm_model: str = "llama3.2"
    retrieval_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 100
    reset_vectorstore_on_refresh: bool = True
    log_level: str = "INFO"
    logging_config_path: Optional[Path] = field(
        default_factory=lambda: DEFAULT_LOGGING_PATH if DEFAULT_LOGGING_PATH.exists() else None
    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        """Create an ``AppConfig`` from raw data, converting known paths."""

        normalised: Dict[str, Any] = {}
        for key, value in data.items():
            if key.endswith("_dir") or key.endswith("_directory") or key.endswith("_path"):
                normalised[key] = Path(value)
            else:
                normalised[key] = value
        return cls(**normalised)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        """Load configuration from a YAML file if it exists, otherwise defaults."""

        config_path = path or DEFAULT_SETTINGS_PATH
        if config_path.exists():
            try:
                import yaml  # type: ignore
            except ImportError as exc:  # pragma: no cover - defensive guard
                logging.getLogger(__name__).warning(
                    "PyYAML is not installed (%s); falling back to default configuration.", exc
                )
                return cls()

            with config_path.open("r", encoding="utf-8") as stream:
                data = yaml.safe_load(stream) or {}
            if not isinstance(data, dict):
                raise ValueError(f"Invalid configuration structure in {config_path!s}")
            return cls.from_dict(data)

        return cls()

    def ensure_directories(self) -> None:
        """Ensure required directories exist."""

        for path in (self.data_source_dir, self.data_processed_dir, self.persist_directory):
            Path(path).mkdir(parents=True, exist_ok=True)


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Convenience loader used by entrypoints."""

    config = AppConfig.load(path=path)
    config.ensure_directories()
    return config
