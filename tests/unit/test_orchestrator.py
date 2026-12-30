from __future__ import annotations

from pathlib import Path

from tests.conftest import write_tone

from music_intelligence.core.types import AudioReference, AudioTrack, IntelligenceRequest
from music_intelligence.modules.similarity.module import SimilarityModule
from music_intelligence.orchestration.orchestrator import Orchestrator, default_modules


def test_orchestrator_records_unavailable_modules(
    tmp_path: Path,
    audio_config,
    runtime_config,
    fake_encoder,
) -> None:
    query_path = write_tone(tmp_path / "query.wav")
    candidate_path = write_tone(tmp_path / "cand.wav", frequency=330.0)
    query = AudioTrack(track_id="query", reference=AudioReference(path=query_path))
    candidate = AudioTrack(track_id="cand", reference=AudioReference(path=candidate_path))
    similarity = SimilarityModule(fake_encoder, audio_config, runtime_config)
    orchestrator = Orchestrator(default_modules(similarity))
    result = orchestrator.run(
        IntelligenceRequest(
            query=query,
            modules=("similarity", "mood", "genre", "unknown"),
            candidates=(candidate,),
        )
    )
    assert result.similarity is not None
    assert result.mood is None
    assert result.genre is None
    unavailable = {item.name for item in result.unavailable}
    assert unavailable == {"mood", "genre", "unknown"}
    assert result.ranking[0].track_id == "cand"


def test_orchestrator_does_not_invent_unavailable_results(
    tmp_path: Path,
    audio_config,
    runtime_config,
    fake_encoder,
) -> None:
    query = AudioTrack(
        track_id="query",
        reference=AudioReference(path=write_tone(tmp_path / "query.wav")),
    )
    orchestrator = Orchestrator(
        default_modules(SimilarityModule(fake_encoder, audio_config, runtime_config))
    )
    result = orchestrator.run(IntelligenceRequest(query=query, modules=("energy", "vocals")))
    assert result.energy is None
    assert result.vocals is None
    assert {item.name for item in result.unavailable} == {"energy", "vocals"}
