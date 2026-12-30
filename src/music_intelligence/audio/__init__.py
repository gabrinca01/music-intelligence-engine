"""Audio loading, windowing, encoding, pooling, and representation extraction."""

from music_intelligence.audio.encoder import AudioEncoder, WindowEmbedding
from music_intelligence.audio.mert import MertEncoder, default_mert_config
from music_intelligence.audio.pooling import mean_pool_frames, mean_pool_time, mean_pool_windows
from music_intelligence.audio.preprocess import ProcessedRecording, preprocess_recording
from music_intelligence.audio.representation import extract_representation
from music_intelligence.audio.windows import (
    evaluation_windows,
    force_declared_stimulus_length,
    require_six_unpadded_windows,
    segment_windows,
)

__all__ = [
    "AudioEncoder",
    "MertEncoder",
    "ProcessedRecording",
    "WindowEmbedding",
    "default_mert_config",
    "evaluation_windows",
    "extract_representation",
    "force_declared_stimulus_length",
    "mean_pool_frames",
    "mean_pool_time",
    "mean_pool_windows",
    "preprocess_recording",
    "require_six_unpadded_windows",
    "segment_windows",
]
