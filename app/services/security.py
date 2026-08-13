"""
app/services/security.py
───────────────────────
Lightweight API key guard for production hardening.

Behavior:
- If settings.api_key is empty, auth is disabled (developer mode).
- If settings.api_key is set, clients must send matching X-API-Key header.
"""
from __future__ import annotations

from fastapi import Header, HTTPException, status

from app.config import settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce API key only when configured."""
    expected = settings.api_key.strip()
    if not expected:
        return

    if not x_api_key or x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "API-Key"},
        )
