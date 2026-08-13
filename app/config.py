"""Centralized application settings."""
from __future__ import annotations

from pathlib import Path
from typing import FrozenSet

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Upload limits ────────────────────────────────────────────────────────
    max_file_size_mb: int = 50
    max_pages_before_chunk: int = 10
    chunk_size: int = 10

    # ── Directories ──────────────────────────────────────────────────────────
    upload_temp_dir: Path = Path("./tmp_uploads")
    chunks_dir: Path = Path("./chunks")
    chroma_db_dir: Path = Path("./chroma_db")
    data_dir: Path = Path("./data")

    # ── Feature flags ────────────────────────────────────────────────────────
    ocr_enabled: bool = True
    log_level: str = "INFO"
    api_key: str = ""
    cors_allow_origins: str = "http://localhost:8501"

    # ── Ollama ───────────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "qwen2.5-coder:7b"
    ollama_embed_model: str = "nomic-embed-text:latest"
    ollama_timeout_seconds: int = 120

    # ── LLM generation params ────────────────────────────────────────────────
    llm_temperature: float = 0.1
    llm_top_p: float = 0.9
    llm_max_tokens: int = 512
    llm_repeat_penalty: float = 1.2

    # ── RAG / Retrieval ──────────────────────────────────────────────────────
    retrieval_top_k: int = 5
    hybrid_alpha: float = 0.5        # 0.0 = BM25-only, 1.0 = semantic-only
    max_context_tokens: int = 3000
    max_prompt_tokens: int = 8192

    # ── Confidence thresholds ────────────────────────────────────────────────
    confidence_flag_threshold: float = 65.0   # Below this → flagged for review
    ocr_min_confidence: float = 70.0          # Below this → OCR block flagged
    confidence_weights: dict = {
        "semantic": 0.40,
        "llm": 0.35,
        "ocr": 0.15,
        "entity": 0.10,
    }

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_docs_collection: str = "document_embeddings"

    # ── Job queue ────────────────────────────────────────────────────────────
    max_queue_size: int = 100
    worker_concurrency: int = 1        # 1 to avoid VRAM contention

    # ── Derived properties ───────────────────────────────────────────────────
    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def abbreviations_path(self) -> Path:
        return self.data_dir / "abbreviations.json"

    @property
    def cors_allow_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    # ── Static maps ──────────────────────────────────────────────────────────
    ALLOWED_MIME_TYPES: dict[str, str] = {
        "application/pdf": "pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
        "image/png": "png",
        "image/jpeg": "jpg",
    }

    ALLOWED_EXTENSIONS: FrozenSet[str] = frozenset({".pdf", ".docx", ".pptx", ".png", ".jpg", ".jpeg"})

    EXT_TO_MIME: dict[str, list[str]] = {
        ".pdf": ["application/pdf"],
        ".docx": [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
        ],
        ".pptx": [
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/zip",
        ],
        ".png": ["image/png"],
        ".jpg": ["image/jpeg"],
        ".jpeg": ["image/jpeg"],
    }

    # Supported Tesseract language codes for Indian languages
    INDIAN_LANGUAGE_PACKS: list[str] = [
        "eng", "hin", "tam", "tel", "kan", "mal", "guj", "mar",
        "pan", "ben", "ori", "asm", "urd", "nep",
    ]


settings = Settings()
