"""Cache identity helpers for embedding directories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from music_intelligence.infrastructure.hashing import sha256_text


@dataclass(frozen=True)
class CacheIdentity:
    """Fingerprint of the inputs that can change stored embeddings."""

    fingerprint: str
    directory: Path


def cache_fingerprint(payload: str) -> str:
    """Hash a canonical JSON payload that describes one extraction run."""
    return sha256_text(payload)
