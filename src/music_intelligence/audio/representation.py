"""Extract a pooled audio representation from one track."""

from __future__ import annotations

from music_intelligence.audio.encoder import AudioEncoder
from music_intelligence.audio.pooling import mean_pool_windows
from music_intelligence.audio.preprocess import preprocess_recording
from music_intelligence.core.types import (
    AudioRepresentation,
    AudioTrack,
    RepresentationMetadata,
)
from music_intelligence.infrastructure.config_models import AudioConfig, RuntimeConfig


def extract_representation(
    track: AudioTrack,
    encoder: AudioEncoder,
    audio_config: AudioConfig,
    runtime: RuntimeConfig,
) -> AudioRepresentation:
    """Load, window, encode, and mean-pool one track."""
    processed = preprocess_recording(track.reference.path, audio_config)
    encoded = encoder.encode_windows(
        [window.samples for window in processed.windows],
        runtime.batch_size,
        valid_samples=[window.valid_samples for window in processed.windows],
    )
    vector = mean_pool_windows([item.vector for item in encoded])
    metadata = RepresentationMetadata(
        encoder_name=encoder.name,
        encoder_revision=encoder.revision,
        layer=encoder.layer,
        pooling=encoder.pooling,
        sample_rate=encoder.sample_rate,
        window_seconds=audio_config.segment_duration_seconds,
        window_overlap_seconds=audio_config.segment_overlap_seconds,
        window_count=len(processed.windows),
        embedding_dimension=int(vector.shape[0]),
    )
    return AudioRepresentation(track_id=track.track_id, vector=vector, metadata=metadata)
