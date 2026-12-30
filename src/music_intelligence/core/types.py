"""Explicit domain objects for tracks, requests, and specialist results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from music_intelligence.core.constants import (
    MERT_MODEL_ID,
    MERT_REVISION,
    SIMILARITY_LAYER_NAME,
    SIMILARITY_METRIC,
    SIMILARITY_POOLING,
)


@dataclass(frozen=True)
class AudioReference:
    """Pointer to a local audio file. The engine does not download audio."""

    path: Path
    uri: str | None = None


@dataclass(frozen=True)
class AudioMetadata:
    """Optional descriptive metadata. Licenses are recorded separately."""

    title: str | None = None
    artist_name: str | None = None
    duration_seconds: float | None = None
    audio_license: str | None = None
    metadata_license: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioTrack:
    """One recording submitted for analysis or retrieval."""

    track_id: str
    reference: AudioReference
    metadata: AudioMetadata = field(default_factory=AudioMetadata)


@dataclass(frozen=True)
class AudioSegment:
    """One encoder window cut from a preprocessed waveform."""

    index: int
    start_sample: int
    end_sample: int
    valid_samples: int
    padded: bool
    samples: np.ndarray
    sample_rate: int


@dataclass(frozen=True)
class RepresentationMetadata:
    """How an audio representation was produced."""

    encoder_name: str
    encoder_revision: str
    layer: str
    pooling: str
    sample_rate: int
    window_seconds: float
    window_overlap_seconds: float
    window_count: int
    embedding_dimension: int
    metric_hint: str = SIMILARITY_METRIC


@dataclass(frozen=True)
class AudioRepresentation:
    """Pooled recording vector plus the metadata needed to compare it."""

    track_id: str
    vector: np.ndarray
    metadata: RepresentationMetadata

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=np.float32)
        if vector.ndim != 1:
            raise ValueError("AudioRepresentation.vector must be 1-d")
        object.__setattr__(self, "vector", vector)


@dataclass(frozen=True)
class ModuleCapability:
    """Declared specialist capability and whether a model currently backs it."""

    name: str
    available: bool
    result_type: str
    description: str
    reason: str | None = None


@dataclass(frozen=True)
class HardConstraint:
    """A requirement that a candidate must satisfy."""

    field: str
    operator: str
    value: Any


@dataclass(frozen=True)
class SoftPreference:
    """A ranking hint that does not exclude candidates."""

    field: str
    value: Any
    weight: float = 1.0


@dataclass(frozen=True)
class RankedCandidate:
    """One gallery item after similarity ranking."""

    track_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class SimilarityResult:
    """Pairwise or ranked similarity from frozen audio representations."""

    query_track_id: str
    metric: str
    layer: str
    encoder_name: str
    encoder_revision: str
    pooling: str
    candidates: tuple[RankedCandidate, ...]
    query_vector_dimension: int
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MoodResult:
    """Mood analysis output. Unavailable until a mood model is attached."""

    track_id: str
    available: bool
    labels: tuple[str, ...] = ()
    scores: tuple[tuple[str, float], ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class GenreResult:
    """Genre analysis output. Unavailable until a genre model is attached."""

    track_id: str
    available: bool
    labels: tuple[str, ...] = ()
    scores: tuple[tuple[str, float], ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class EnergyResult:
    """Energy analysis output. Unavailable until an energy model is attached."""

    track_id: str
    available: bool
    value: float | None = None
    scale: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class RhythmResult:
    """Rhythm analysis output. Unavailable until a rhythm model is attached."""

    track_id: str
    available: bool
    tempo_bpm: float | None = None
    meter: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class InstrumentationResult:
    """Instrumentation output. Unavailable until an instrumentation model is attached."""

    track_id: str
    available: bool
    instruments: tuple[str, ...] = ()
    scores: tuple[tuple[str, float], ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class VocalResult:
    """Vocal analysis output. Unavailable until a vocal model is attached."""

    track_id: str
    available: bool
    has_vocals: bool | None = None
    vocal_style: str | None = None
    reason: str | None = None


SpecialistResult = (
    SimilarityResult
    | MoodResult
    | GenreResult
    | EnergyResult
    | RhythmResult
    | InstrumentationResult
    | VocalResult
)


@dataclass(frozen=True)
class IntelligenceRequest:
    """Structured request handled by the orchestrator."""

    query: AudioTrack
    modules: tuple[str, ...] = ("similarity",)
    candidates: tuple[AudioTrack, ...] = ()
    hard_constraints: tuple[HardConstraint, ...] = ()
    soft_preferences: tuple[SoftPreference, ...] = ()
    top_k: int | None = None


@dataclass(frozen=True)
class UnavailableCapability:
    """A requested module that could not run."""

    name: str
    reason: str


@dataclass(frozen=True)
class IntelligenceResult:
    """Combined orchestrator output with explicit specialist results."""

    query_track_id: str
    similarity: SimilarityResult | None = None
    mood: MoodResult | None = None
    genre: GenreResult | None = None
    energy: EnergyResult | None = None
    rhythm: RhythmResult | None = None
    instrumentation: InstrumentationResult | None = None
    vocals: VocalResult | None = None
    unavailable: tuple[UnavailableCapability, ...] = ()
    ranking: tuple[RankedCandidate, ...] = ()
    notes: tuple[str, ...] = ()


def default_similarity_metadata(
    *,
    window_count: int,
    embedding_dimension: int,
    encoder_name: str = MERT_MODEL_ID,
    encoder_revision: str = MERT_REVISION,
    layer: str = SIMILARITY_LAYER_NAME,
    pooling: str = SIMILARITY_POOLING,
    sample_rate: int = 24000,
    window_seconds: float = 5.0,
    window_overlap_seconds: float = 0.0,
) -> RepresentationMetadata:
    return RepresentationMetadata(
        encoder_name=encoder_name,
        encoder_revision=encoder_revision,
        layer=layer,
        pooling=pooling,
        sample_rate=sample_rate,
        window_seconds=window_seconds,
        window_overlap_seconds=window_overlap_seconds,
        window_count=window_count,
        embedding_dimension=embedding_dimension,
    )
