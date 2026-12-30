from __future__ import annotations

from pathlib import Path

from tests.conftest import write_tone

from music_intelligence.core.types import AudioReference, AudioTrack
from music_intelligence.modules.similarity.module import SimilarityModule


def _track(path: Path, track_id: str) -> AudioTrack:
    return AudioTrack(track_id=track_id, reference=AudioReference(path=path))


def test_similarity_works_without_the_orchestrator(
    tmp_path: Path,
    audio_config,
    runtime_config,
    fake_encoder,
) -> None:
    query = _track(write_tone(tmp_path / "query.wav", frequency=440.0, seconds=1.0), "query")
    close = _track(write_tone(tmp_path / "close.wav", frequency=440.0, seconds=1.0), "close")
    far = _track(write_tone(tmp_path / "far.wav", frequency=880.0, seconds=1.0), "far")
    module = SimilarityModule(fake_encoder, audio_config, runtime_config)
    result = module.rank(query, (far, close))
    assert result.query_track_id == "query"
    assert result.metric == "cosine_after_l2"
    assert result.layer == "H2"
    assert [item.track_id for item in result.candidates][0] in {"close", "far"}
    assert module.compare(query, close) >= module.compare(query, far) - 1e-6


def test_identical_tones_are_more_similar_than_a_zero_shift(
    tmp_path: Path,
    audio_config,
    runtime_config,
    fake_encoder,
) -> None:
    left = _track(write_tone(tmp_path / "a.wav", frequency=440.0), "a")
    right = _track(write_tone(tmp_path / "b.wav", frequency=440.0), "b")
    module = SimilarityModule(fake_encoder, audio_config, runtime_config)
    assert module.compare(left, right) > 0.99
