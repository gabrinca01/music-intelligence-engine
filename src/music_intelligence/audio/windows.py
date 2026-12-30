"""Fixed-duration windowing for encoders with a short audio context."""

from __future__ import annotations

import numpy as np

from music_intelligence.core.constants import (
    EVALUATION_EXCERPT_SECONDS,
    EVALUATION_SAMPLE_COUNT,
    EVALUATION_WINDOW_COUNT,
    MERT_SAMPLE_RATE,
    MERT_WINDOW_OVERLAP_SECONDS,
    MERT_WINDOW_SECONDS,
)
from music_intelligence.core.types import AudioSegment
from music_intelligence.infrastructure.exceptions import AudioProcessingError


def segment_windows(
    waveform: np.ndarray,
    sample_rate: int,
    duration_seconds: float,
    overlap_seconds: float,
    incomplete_window: str,
) -> list[AudioSegment]:
    """Split a mono waveform into fixed windows.

    The final incomplete window is either zero-padded to the configured duration
    or dropped. A recording shorter than one window is kept and padded when the
    policy is ``pad``, and also kept when it is the only window under ``drop``.
    """
    if waveform.ndim != 1:
        raise AudioProcessingError("Windowing expects a mono waveform", reason="invalid_waveform")
    window_size = int(round(duration_seconds * sample_rate))
    hop = int(round((duration_seconds - overlap_seconds) * sample_rate))
    if window_size < 1 or hop < 1:
        raise AudioProcessingError("Window size and hop must be positive", reason="invalid_window")

    windows: list[AudioSegment] = []
    start = 0
    index = 0
    total = int(waveform.shape[0])
    while start < total:
        end = min(start + window_size, total)
        chunk = waveform[start:end]
        valid = int(chunk.shape[0])
        padded = valid < window_size
        if padded and incomplete_window == "drop" and windows:
            break
        if padded:
            chunk = np.pad(chunk, (0, window_size - valid))
        windows.append(
            AudioSegment(
                index=index,
                start_sample=start,
                end_sample=end,
                valid_samples=valid,
                padded=padded,
                samples=np.asarray(chunk, dtype=np.float32),
                sample_rate=sample_rate,
            )
        )
        index += 1
        if end >= total:
            break
        start += hop
    if not windows:
        raise AudioProcessingError("No audio windows were produced", reason="no_windows")
    return windows


def evaluation_windows(
    waveform: np.ndarray,
    sample_rate: int = MERT_SAMPLE_RATE,
) -> list[AudioSegment]:
    """Return the declared 5-second non-overlapping windows used by evaluation."""
    if sample_rate != MERT_SAMPLE_RATE:
        raise AudioProcessingError(
            f"Expected {MERT_SAMPLE_RATE} Hz audio, got {sample_rate}",
            reason="invalid_sample_rate",
        )
    return segment_windows(
        waveform,
        sample_rate,
        MERT_WINDOW_SECONDS,
        MERT_WINDOW_OVERLAP_SECONDS,
        "pad",
    )


def force_declared_stimulus_length(waveform: np.ndarray) -> np.ndarray:
    """Force a declared 30.000 s, 24 kHz stimulus to exactly 720000 samples.

    Resampling from 44100 Hz can return 720001 samples for a 30.000 s excerpt.
    A one-sample surplus is dropped. A one-sample deficit is padded with a
    trailing zero. Any larger mismatch fails closed.
    """
    samples = np.asarray(waveform, dtype=np.float32)
    if samples.ndim != 1:
        raise AudioProcessingError(
            "Declared stimulus waveform must be mono",
            reason="invalid_waveform",
        )
    n_samples = int(samples.shape[0])
    if n_samples == EVALUATION_SAMPLE_COUNT:
        return samples
    delta = n_samples - EVALUATION_SAMPLE_COUNT
    if abs(delta) > 1:
        raise AudioProcessingError(
            f"Resampled stimulus length {n_samples} differs from {EVALUATION_SAMPLE_COUNT} "
            "by more than 1 sample",
            reason="stimulus_length",
        )
    if delta == 1:
        return np.asarray(samples[:-1], dtype=np.float32)
    padded = np.zeros(EVALUATION_SAMPLE_COUNT, dtype=np.float32)
    padded[:n_samples] = samples
    return padded


def require_six_unpadded_windows(windows: list[AudioSegment]) -> None:
    """Fail closed unless a declared 30 s excerpt yields 6 unpadded windows."""
    if len(windows) != EVALUATION_WINDOW_COUNT:
        raise AudioProcessingError(
            f"Declared {EVALUATION_EXCERPT_SECONDS:.0f}s excerpt produced {len(windows)} "
            f"windows; expected {EVALUATION_WINDOW_COUNT}",
            reason="window_count",
        )
    padded = [window.index for window in windows if window.padded]
    if padded:
        raise AudioProcessingError(
            f"Declared excerpt produced padded windows: {padded}",
            reason="padded_window",
        )
