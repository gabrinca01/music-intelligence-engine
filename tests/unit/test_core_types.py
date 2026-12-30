from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from music_intelligence.core.constants import MERT_MODEL_ID, MERT_REVISION, SIMILARITY_LAYER_NAME
from music_intelligence.core.protocol import IntelligenceModule
from music_intelligence.core.types import (
    AudioMetadata,
    AudioReference,
    AudioRepresentation,
    AudioTrack,
    IntelligenceRequest,
    MoodResult,
    SimilarityResult,
    default_similarity_metadata,
)
from music_intelligence.modules.mood.module import MoodModule
from music_intelligence.modules.similarity.module import SimilarityModule


def test_audio_track_keeps_reference_and_metadata() -> None:
    track = AudioTrack(
        track_id="t1",
        reference=AudioReference(path=Path("tone.wav")),
        metadata=AudioMetadata(title="Tone", artist_name="Example"),
    )
    assert track.track_id == "t1"
    assert track.metadata.artist_name == "Example"


def test_representation_requires_a_vector() -> None:
    metadata = default_similarity_metadata(window_count=1, embedding_dimension=2)
    representation = AudioRepresentation(
        track_id="t1",
        vector=np.asarray([0.1, 0.2], dtype=np.float32),
        metadata=metadata,
    )
    assert representation.vector.shape == (2,)
    assert metadata.encoder_name == MERT_MODEL_ID
    assert metadata.encoder_revision == MERT_REVISION
    assert metadata.layer == SIMILARITY_LAYER_NAME


def test_representation_rejects_a_matrix() -> None:
    metadata = default_similarity_metadata(window_count=1, embedding_dimension=2)
    with pytest.raises(ValueError, match="1-d"):
        AudioRepresentation(
            track_id="t1",
            vector=np.asarray([[0.1, 0.2]], dtype=np.float32),
            metadata=metadata,
        )


def test_request_defaults_to_similarity() -> None:
    track = AudioTrack(track_id="t1", reference=AudioReference(path=Path("tone.wav")))
    request = IntelligenceRequest(query=track)
    assert request.modules == ("similarity",)


def test_specialist_results_are_distinct_types() -> None:
    similarity = SimilarityResult(
        query_track_id="t1",
        metric="cosine_after_l2",
        layer="H2",
        encoder_name="fake",
        encoder_revision="x",
        pooling="mean_hidden_state",
        candidates=(),
        query_vector_dimension=8,
    )
    mood = MoodResult(track_id="t1", available=False, reason="pending")
    assert type(similarity) is not type(mood)


def test_modules_satisfy_the_protocol(audio_config, runtime_config, fake_encoder) -> None:
    similarity = SimilarityModule(fake_encoder, audio_config, runtime_config)
    mood = MoodModule()
    assert isinstance(similarity, IntelligenceModule)
    assert isinstance(mood, IntelligenceModule)
