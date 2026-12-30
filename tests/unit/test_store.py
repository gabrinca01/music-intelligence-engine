from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from music_intelligence.infrastructure.store import (
    EmbeddingStore,
    TrackEmbeddingRecord,
    WindowEmbeddingRecord,
)


def test_embedding_metadata_round_trip(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "run")
    track = TrackEmbeddingRecord(
        track_id="track_1",
        encoder_name="m-a-p/MERT-v1-95M",
        encoder_revision="12af15fef9d0ac838c3f475bfbbf26d2060dd4f5",
        embedding_dimension=2,
        window_count=1,
        pooling="mean_hidden_state",
        extracted_at="2026-12-28T00:00:00+00:00",
        status="ok",
        layer="H2",
    )
    window = WindowEmbeddingRecord(
        track_id="track_1",
        window_index=0,
        start_sample=0,
        end_sample=10,
        valid_samples=10,
        padded=False,
        status="ok",
    )
    store.write(
        metadata={"fingerprint": "abc", "track_count": 1},
        tracks=[track],
        track_ids=["track_1"],
        embeddings=np.asarray([[0.1, 0.2]], dtype=np.float32),
        windows=[window],
        window_track_ids=["track_1"],
        window_vectors=np.asarray([[0.1, 0.2]], dtype=np.float32),
    )
    saved = json.loads((tmp_path / "run" / "tracks.jsonl").read_text(encoding="utf-8"))
    assert saved["track_id"] == "track_1"
    assert saved["layer"] == "H2"
    records, vectors, ids = store.load_successes()
    assert ids == ["track_1"]
    assert records[0].encoder_revision == "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
    np.testing.assert_allclose(vectors, [[0.1, 0.2]])
