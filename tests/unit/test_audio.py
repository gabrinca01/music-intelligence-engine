from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.conftest import write_tone

from music_intelligence.audio.loader import load_audio
from music_intelligence.audio.preprocess import preprocess_recording, resample_waveform, to_mono
from music_intelligence.audio.windows import (
    evaluation_windows,
    force_declared_stimulus_length,
    require_six_unpadded_windows,
    segment_windows,
)
from music_intelligence.infrastructure.exceptions import AudioProcessingError


def test_missing_audio_is_reported(tmp_path: Path) -> None:
    with pytest.raises(AudioProcessingError) as exc:
        load_audio(tmp_path / "missing.wav")
    assert exc.value.reason == "missing_file"


def test_corrupt_audio_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "broken.wav"
    path.write_bytes(b"this is not audio")
    with pytest.raises(AudioProcessingError) as exc:
        load_audio(path)
    assert exc.value.reason == "corrupt_or_unreadable"


def test_unsupported_extension_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("nope", encoding="utf-8")
    with pytest.raises(AudioProcessingError) as exc:
        load_audio(path)
    assert exc.value.reason == "unsupported_format"


def test_stereo_audio_is_averaged_to_mono(tmp_path: Path) -> None:
    path = write_tone(tmp_path / "stereo.wav", channels=2, seconds=1.0)
    loaded = load_audio(path)
    mono = to_mono(loaded.samples)
    assert loaded.channels == 2
    assert mono.ndim == 1
    np.testing.assert_allclose(mono, loaded.samples.mean(axis=0), atol=1e-6)


def test_resampling_changes_the_sample_count() -> None:
    waveform = np.sin(np.linspace(0, 8 * np.pi, 16000, dtype=np.float32))
    resampled = resample_waveform(waveform, 16000, 24000)
    assert resampled.shape[0] == 24000


def test_segmentation_pads_the_final_incomplete_window() -> None:
    sample_rate = 24000
    waveform = np.ones(int(sample_rate * 6.0), dtype=np.float32)
    windows = segment_windows(waveform, sample_rate, 5.0, 0.0, "pad")
    assert len(windows) == 2
    assert windows[0].padded is False
    assert windows[1].padded is True
    assert windows[1].valid_samples == sample_rate
    assert windows[1].samples.shape[0] == sample_rate * 5
    assert np.all(windows[1].samples[sample_rate:] == 0)


def test_drop_policy_removes_a_short_final_window() -> None:
    waveform = np.ones(int(24000 * 6.0), dtype=np.float32)
    windows = segment_windows(waveform, 24000, 5.0, 0.0, "drop")
    assert len(windows) == 1
    assert windows[0].padded is False


def test_thirty_second_excerpt_yields_six_unpadded_windows() -> None:
    waveform = np.ones(720000, dtype=np.float32)
    windows = evaluation_windows(waveform)
    require_six_unpadded_windows(windows)
    assert len(windows) == 6
    assert all(window.padded is False for window in windows)


def test_one_sample_stimulus_surplus_is_trimmed() -> None:
    waveform = np.ones(720001, dtype=np.float32)
    trimmed = force_declared_stimulus_length(waveform)
    assert trimmed.shape[0] == 720000
    require_six_unpadded_windows(evaluation_windows(trimmed))


def test_preprocess_resamples_and_windows(tmp_path: Path, audio_config) -> None:
    path = write_tone(tmp_path / "tone.wav", sample_rate=16000, seconds=6.0)
    processed = preprocess_recording(path, audio_config)
    assert processed.resampled is True
    assert processed.sample_rate == 24000
    assert len(processed.windows) == 2
    assert processed.windows[1].padded is True
