from __future__ import annotations

from music_intelligence.audio.mert import _resolved_revision
from music_intelligence.core.constants import MERT_REVISION


class _Config:
    def __init__(self, commit: str | None) -> None:
        self._commit_hash = commit


class _Model:
    def __init__(self, commit: str | None) -> None:
        self.config = _Config(commit)


def test_resolved_revision_uses_the_loaded_commit_hash() -> None:
    assert _resolved_revision(_Model(MERT_REVISION), "main") == MERT_REVISION


def test_resolved_revision_falls_back_to_the_requested_revision() -> None:
    assert _resolved_revision(_Model(None), MERT_REVISION) == MERT_REVISION
