"""Dispatch structured requests to specialist modules.

The orchestrator does not call Spotify and does not use a language model.
Unavailable capabilities are recorded instead of being invented.
"""

from __future__ import annotations

from music_intelligence.core.protocol import IntelligenceModule
from music_intelligence.core.types import (
    AudioTrack,
    EnergyResult,
    GenreResult,
    HardConstraint,
    InstrumentationResult,
    IntelligenceRequest,
    IntelligenceResult,
    MoodResult,
    RankedCandidate,
    RhythmResult,
    SimilarityResult,
    SoftPreference,
    UnavailableCapability,
    VocalResult,
)
from music_intelligence.infrastructure.exceptions import (
    CapabilityUnavailableError,
    OrchestrationError,
)
from music_intelligence.modules.similarity.module import SimilarityModule


class Orchestrator:
    """Combine specialist results for one structured request."""

    def __init__(self, modules: dict[str, IntelligenceModule]) -> None:
        self._modules = dict(modules)

    def capabilities(self) -> dict[str, object]:
        return {name: module.capability for name, module in self._modules.items()}

    def run(self, request: IntelligenceRequest) -> IntelligenceResult:
        if not request.modules:
            raise OrchestrationError("IntelligenceRequest.modules must not be empty")

        unavailable: list[UnavailableCapability] = []
        similarity: SimilarityResult | None = None
        mood: MoodResult | None = None
        genre: GenreResult | None = None
        energy: EnergyResult | None = None
        rhythm: RhythmResult | None = None
        instrumentation: InstrumentationResult | None = None
        vocals: VocalResult | None = None
        ranking: tuple[RankedCandidate, ...] = ()
        notes: list[str] = []

        filtered_candidates = _apply_hard_constraints(request.candidates, request.hard_constraints)
        if request.hard_constraints:
            notes.append(
                "Hard constraints kept "
                f"{len(filtered_candidates)} of {len(request.candidates)} candidates."
            )

        for name in request.modules:
            module = self._modules.get(name)
            if module is None:
                unavailable.append(
                    UnavailableCapability(
                        name=name,
                        reason="No module is registered for this name.",
                    )
                )
                continue
            if not module.capability.available:
                unavailable.append(
                    UnavailableCapability(
                        name=name,
                        reason=module.capability.reason or "Capability is declared unavailable.",
                    )
                )
                continue
            try:
                if name == "similarity":
                    similarity_module = module
                    if not isinstance(similarity_module, SimilarityModule):
                        raise OrchestrationError("similarity module must be a SimilarityModule")
                    similarity = similarity_module.rank(
                        request.query,
                        filtered_candidates,
                        top_k=request.top_k,
                    )
                    ranking = _apply_soft_preferences(
                        similarity.candidates,
                        filtered_candidates,
                        request.soft_preferences,
                    )
                    similarity = SimilarityResult(
                        query_track_id=similarity.query_track_id,
                        metric=similarity.metric,
                        layer=similarity.layer,
                        encoder_name=similarity.encoder_name,
                        encoder_revision=similarity.encoder_revision,
                        pooling=similarity.pooling,
                        candidates=ranking,
                        query_vector_dimension=similarity.query_vector_dimension,
                        notes=similarity.notes,
                    )
                else:
                    result = module.analyze(request.query)
                    if isinstance(result, MoodResult):
                        mood = result
                    elif isinstance(result, GenreResult):
                        genre = result
                    elif isinstance(result, EnergyResult):
                        energy = result
                    elif isinstance(result, RhythmResult):
                        rhythm = result
                    elif isinstance(result, InstrumentationResult):
                        instrumentation = result
                    elif isinstance(result, VocalResult):
                        vocals = result
            except CapabilityUnavailableError as exc:
                unavailable.append(UnavailableCapability(name=exc.capability, reason=exc.reason))

        return IntelligenceResult(
            query_track_id=request.query.track_id,
            similarity=similarity,
            mood=mood,
            genre=genre,
            energy=energy,
            rhythm=rhythm,
            instrumentation=instrumentation,
            vocals=vocals,
            unavailable=tuple(unavailable),
            ranking=ranking,
            notes=tuple(notes),
        )


def default_modules(similarity: SimilarityModule) -> dict[str, IntelligenceModule]:
    from music_intelligence.modules.energy.module import EnergyModule
    from music_intelligence.modules.genre.module import GenreModule
    from music_intelligence.modules.instrumentation.module import InstrumentationModule
    from music_intelligence.modules.mood.module import MoodModule
    from music_intelligence.modules.rhythm.module import RhythmModule
    from music_intelligence.modules.vocals.module import VocalsModule

    return {
        "similarity": similarity,
        "mood": MoodModule(),
        "genre": GenreModule(),
        "energy": EnergyModule(),
        "rhythm": RhythmModule(),
        "instrumentation": InstrumentationModule(),
        "vocals": VocalsModule(),
    }


def _apply_hard_constraints(
    candidates: tuple[AudioTrack, ...],
    constraints: tuple[HardConstraint, ...],
) -> tuple[AudioTrack, ...]:
    kept: list[AudioTrack] = []
    for candidate in candidates:
        if all(_matches_constraint(candidate, constraint) for constraint in constraints):
            kept.append(candidate)
    return tuple(kept)


def _matches_constraint(track: AudioTrack, constraint: HardConstraint) -> bool:
    actual = _field_value(track, constraint.field)
    if constraint.operator == "eq":
        return actual == constraint.value
    if constraint.operator == "neq":
        return actual != constraint.value
    if constraint.operator == "contains":
        if isinstance(actual, list | tuple | set):
            return constraint.value in actual
        if isinstance(actual, str) and isinstance(constraint.value, str):
            return constraint.value in actual
        return False
    raise OrchestrationError(f"Unsupported hard-constraint operator: {constraint.operator}")


def _apply_soft_preferences(
    ranking: tuple[RankedCandidate, ...],
    candidates: tuple[AudioTrack, ...],
    preferences: tuple[SoftPreference, ...],
) -> tuple[RankedCandidate, ...]:
    if not preferences or not ranking:
        return ranking
    by_id = {candidate.track_id: candidate for candidate in candidates}
    rescored: list[tuple[float, int, RankedCandidate]] = []
    for item in ranking:
        track = by_id.get(item.track_id)
        bonus = 0.0
        if track is not None:
            for preference in preferences:
                actual = _field_value(track, preference.field)
                if actual == preference.value or (
                    isinstance(actual, list | tuple | set) and preference.value in actual
                ):
                    bonus += preference.weight
        rescored.append((item.score + bonus, item.rank, item))
    rescored.sort(key=lambda row: (-row[0], row[1], row[2].track_id))
    return tuple(
        RankedCandidate(track_id=item.track_id, score=item.score, rank=rank)
        for rank, (_score, _old_rank, item) in enumerate(rescored, start=1)
    )


def _field_value(track: AudioTrack, field: str) -> object:
    if field == "track_id":
        return track.track_id
    if field == "artist_name":
        return track.metadata.artist_name
    if field == "title":
        return track.metadata.title
    extra = track.metadata.extra
    if field in extra:
        return extra[field]
    return None
