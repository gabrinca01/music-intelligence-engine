from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music_intelligence.audio.encoder import AudioEncoder, WindowEmbedding
from music_intelligence.infrastructure.config_models import AudioConfig, RuntimeConfig


def write_tone(
    path: Path,
    *,
    sample_rate: int = 24000,
    seconds: float = 1.0,
    channels: int = 1,
    frequency: float = 440.0,
) -> Path:
    frames = int(sample_rate * seconds)
    time = np.arange(frames, dtype=np.float32) / float(sample_rate)
    mono = 0.2 * np.sin(2 * np.pi * frequency * time)
    audio = mono if channels == 1 else np.stack([mono, mono * 0.5], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sample_rate)
    return path


class FakeEncoder(AudioEncoder):
    """Deterministic encoder used by unit tests. It does not load MERT."""

    def __init__(self, dimension: int = 8) -> None:
        self._dimension = dimension

    @property
    def name(self) -> str:
        return "fake-encoder"

    @property
    def revision(self) -> str:
        return "test-revision"

    @property
    def sample_rate(self) -> int:
        return 24000

    @property
    def embedding_dimension(self) -> int:
        return self._dimension

    @property
    def pooling(self) -> str:
        return "mean_hidden_state"

    @property
    def layer(self) -> str:
        return "H2"

    def encode_windows(
        self,
        windows: list[np.ndarray],
        batch_size: int,
        valid_samples: list[int] | None = None,
    ) -> list[WindowEmbedding]:
        lengths = valid_samples or [int(window.shape[0]) for window in windows]
        encoded: list[WindowEmbedding] = []
        for window, valid in zip(windows, lengths, strict=True):
            chunk = np.asarray(window[:valid], dtype=np.float32)
            stats = np.array(
                [
                    float(chunk.mean()) if chunk.size else 0.0,
                    float(chunk.std()) if chunk.size else 0.0,
                    float(np.max(np.abs(chunk))) if chunk.size else 0.0,
                    float(valid),
                ],
                dtype=np.float32,
            )
            vector = np.zeros(self._dimension, dtype=np.float32)
            vector[: min(self._dimension, stats.shape[0])] = stats[: self._dimension]
            if np.allclose(vector, 0):
                vector[0] = 1.0
            encoded.append(WindowEmbedding(vector=vector, pooling=self.pooling, layer=self.layer))
        return encoded


@pytest.fixture
def audio_config() -> AudioConfig:
    return AudioConfig(
        sample_rate=24000,
        channels="mono",
        segment_duration_seconds=5.0,
        segment_overlap_seconds=0.0,
        incomplete_window="pad",
        min_duration_seconds=0.5,
        max_duration_seconds=900.0,
    )


@pytest.fixture
def runtime_config() -> RuntimeConfig:
    return RuntimeConfig(batch_size=2, device="cpu", seed=42, log_level="INFO")


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()
