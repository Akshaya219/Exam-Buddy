"""
app/utils/helpers.py
─────────────────────
Stateless utility functions: ID generation, hashing, timestamps, text helpers.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path

import aiofiles

try:
    from nanoid import generate as _nanoid_generate

    def _short_id(size: int = 8) -> str:
        return _nanoid_generate(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789", size=size
        )

except ImportError:  # pragma: no cover — fallback for environments without nanoid
    import secrets

    def _short_id(size: int = 8) -> str:  # type: ignore[misc]
        return secrets.token_hex(size // 2)


# ─────────────────────────────────────────────────────────────────────────────
# Public helpers
# ─────────────────────────────────────────────────────────────────────────────


def generate_doc_id() -> str:
    """Return a unique document identifier like ``doc_ab3x9f2k``."""
    return f"doc_{_short_id(8)}"


def utc_now() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(tz=timezone.utc)


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return utc_now().isoformat()


async def sha256_file(path: Path) -> str:
    """
    Async SHA-256 digest of a file.

    Reads in 64 KiB chunks to avoid loading large files into memory.
    Returns the hex digest prefixed with ``sha256_``.
    """
    h = hashlib.sha256()
    async with aiofiles.open(path, "rb") as fh:
        while chunk := await fh.read(65_536):
            h.update(chunk)
    return f"sha256_{h.hexdigest()}"


def content_preview(text: str, n: int = 500) -> str:
    """Return the first *n* characters of *text*, stripped of leading whitespace."""
    return text.strip()[:n]


def estimate_tokens(text: str) -> int:
    """Rough token count: word_count × 1.3 (GPT-style approximation)."""
    return math.ceil(len(text.split()) * 1.3)
