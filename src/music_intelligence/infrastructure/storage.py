"""Storage abstractions for local files. No database is used."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class ArtifactStore(Protocol):
    """Read and write local research artifacts."""

    def exists(self, relative_path: str) -> bool:
        """Return whether an artifact is present."""

    def read_bytes(self, relative_path: str) -> bytes:
        """Read one artifact."""

    def write_bytes(self, relative_path: str, payload: bytes) -> Path:
        """Write one artifact and return its path."""


class LocalArtifactStore:
    """Filesystem store rooted at one directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def exists(self, relative_path: str) -> bool:
        return self._resolve(relative_path).is_file()

    def read_bytes(self, relative_path: str) -> bytes:
        return self._resolve(relative_path).read_bytes()

    def write_bytes(self, relative_path: str, payload: bytes) -> Path:
        path = self._resolve(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def _resolve(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        if self.root.resolve() not in path.parents and path != self.root.resolve():
            raise ValueError(f"Path escapes the store root: {relative_path}")
        return path
